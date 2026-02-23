import math
import os
from copy import deepcopy

import numpy as np
import cvxpy as cp
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from utils.utils import weights_init_


class MinLatMinusConf(object):
    def __init__(self, **configs):
        self.wirelcom = configs['wirelcom']
        self.data_manager = configs['data_manager']
        self.logger = configs['logger']
        self.seed = configs['opt']['seed']

        self.device = configs['opt']['gpu_ids']
        self.num_user = configs['num_user']
        self.num_decision = configs['num_decision']
        self.channel_state = self.wirelcom.channel_data[:, :self.num_user]
        self.his_state_recorder = None
        self.reward_elements_recorder = []
        self.acc_recoder = []
        self.inf_confidence_recoder = []
        self.avg_latency_recoder = []
        self.tot_latency_recoder = []
        self.user_screen_index_recoder = []
        self.user_channel_index_recoder = []

        # we load pre-obtained inference result directly to evaluate the adopted action
        self.inf_result_file_name = configs['task']['inf_result_file_name']
        # format of inf_result: inf_time, deg_time, inf_confidence,
        # A5 (IOU with 0.5 threshold), A75 (IOU with 0.75 threshold)
        self.inf_result = self.data_manager.data_loader(filename=self.inf_result_file_name)
        self.max_num_task_data = configs['task']['max_num_data']
        self.resolution = configs['task']['resolution']
        self.degrade_level = np.array(configs['degrade_level'])
        # each image has 3 channels (R B G), and each pixel is encoded using 8bit (0-255)
        self.task_data_size_wrt_degrade_level = self.degrade_level ** 2 * self.resolution * 8 * 3

        '''
        the sructure of state:
        [[channel_user0_time0, action_user0_time0, ..., channel_userN_time0, action_userN_time0, reward_time0], 
        ...
        [channel_user0_timeT, action_user0_timeT, ..., channel_userN_timeT, action_userN_timeT, reward_timeT]]^transpose
        
        Here, T = self.his_length. The action of each user consists of degradation decision 'degact' 
        and bandwidth allocation 'bandact'.
        As a result, self.state_length_each_user = 3, i.e., '[channel state, degact, bandact]'.
        The total state length in t is self.num_user * self.state_length_each_user + 1
        '''
        self.his_length = configs['opt']['model']['actor_network']['args']['his_length']
        self.state_length_each_user = configs['state_length_per_user']
        self.total_state_length = self.num_user * self.state_length_each_user + 1
        self.user_screen_index = None
        self.user_channel_index = None

        self.winf = configs['weight_factors']['inference']
        self.wdelay = configs['weight_factors']['delay']
        self.scale_reward = configs['weight_factors']['scale_reward']
        self.n_epoch = configs['opt']['model']['which_model']['args']['train']['n_epoch']
        self.scale_channel = configs['weight_factors']['scale_channel']

        data_filename_base = configs['BandAlloc']['dataset']['name']
        channeltype = configs['opt']['model']['wireless_com']['args']['channel']
        pathloss_exp = configs['opt']['model']['wireless_com']['args']['pathloss_exp']
        user_deployment_type = configs['opt']['model']['wireless_com']['args']['user_deployment']['type']
        
        self.cvx_train_data_filename = data_filename_base.format(user_deployment_type, 
                                                                 channeltype, 
                                                                 self.num_user, 
                                                                 pathloss_exp,
                                                                 self.wdelay)
        cp_filename_base = configs['BandAlloc']['cp_filename']
        self.cvx_cp_filename = cp_filename_base.format(os.path.splitext(self.cvx_train_data_filename)[0])
        suffix = os.path.splitext(self.cvx_cp_filename)[0]
        self.cvx_datanorm_filename = 'data_normalizer_' + suffix + '.pickle'

        # we use cvx or a DNN 'BandAllocNet' to performance bandwidth allocation
        self.bandact_solver = configs['BandAlloc']['solver']
        self.data_normalizer = StandardScaler()
        self.bandwidth_allocator_dnn = BandAllocNet(**configs)
        if self.bandact_solver == "dnn":
            self._load_paras_of_bandwidth_allocator_dnn()

        self.observed_state = None
        self.init_degact, self.init_reward = self.env_reset()
        assert not torch.isnan(self.init_reward).any()

    # environment reset / initialization
    def env_reset(self):
        # we cannot reset the env when doing online training
        # self.user_screen_index = np.random.randint(0, self.sample_index_upper_bound, size=(1, self.num_user))
        # self.user_channel_index = np.random.randint(0, self.sample_index_upper_bound)
        # self.user_screen_index = np.random.randint(0, self.sample_index_upper_bound, size=(1, self.num_user))
        
        self.user_screen_index = np.zeros(shape=(1, self.num_user), dtype=int) 
        self.user_channel_index = 0

        obsevered_state_init = np.zeros((self.total_state_length, self.his_length))
        user_channel = self.channel_state[self.user_channel_index, :] * self.scale_channel
        obsevered_state_init[:self.total_state_length - 1:self.state_length_each_user, -1] = user_channel
        self.observed_state = obsevered_state_init
        
        degacts_init = np.random.randint(0, self.num_decision, size=(self.his_length, self.num_user))
        reward_init = torch.zeros(self.his_length, 1, device=self.device)
        
        if self.his_state_recorder is None:
            self.his_state_recorder = obsevered_state_init[:, -1].reshape(-1, 1)

        i = 0
        while i < self.his_length:
            reward = self.env(observed_state=self.observed_state, degact=degacts_init[i, :])
            if reward is not None:
                reward_init[i] = torch.tensor(reward, device=self.device)
                i += 1

        '''
        Reset the index after initialization.
        Attempt to load the user screen index from file.
        If the file does not exist, generate a new random screen index and save it.
        Reset the user channel index to 0 since the channel state is randomly pre-generated.
        '''
        screen_start_index_filename = 'data_screen_start_index_num_user_{}_seed{}.pickle'.format(self.num_user, self.seed)
        try:
            self.user_screen_index = self.data_manager.data_loader(filename=screen_start_index_filename)
        except FileNotFoundError:
            self.user_screen_index = np.random.randint(low=0, high=self.max_num_task_data, 
                                                    size=(1, self.num_user), dtype=int)
            self.logger.log(f"Generated user screen index and save it as {screen_start_index_filename}.")
            self.data_manager.data_saver(mydata=self.user_screen_index,
                                         filename=screen_start_index_filename)
        self.user_channel_index = 0
        
        return torch.tensor(degacts_init, device=self.device), reward_init

    # evaluate the adopted action and obtain the reward
    # after implementing the action, the observed state will also be updated correspondingly
    # the observed state should be in the format of np.ndarray to compute data rate
    def evaluate(self, degact, env_state_update: bool=True):
        degact = degact.detach().cpu().numpy() if isinstance(degact, torch.Tensor) else degact
        reward = self.env(observed_state=self.observed_state, degact=degact, env_state_update=env_state_update)

        reward = torch.tensor(reward, device=self.device) if reward is not None else reward

        return reward

    def env(self, observed_state: np.ndarray, degact: np.ndarray, env_state_update: bool=True):
        """
        Input:
        observed_state: history state of users in the past self.his_length time slots
        degact: degradation decisions of users
        env_state_update: update indicator of environment state
        Output: obsevered reward, updated observed_state, and a reward recorder including infernce confidence and delay
        """

        # the channel state is scaled by self.scale_channel when initializing / updating (see line 82 and 167)
        # so we need to scale it down by self.scale_channel before using it to determine bandwidth allocation
        latest_channel = observed_state[:self.total_state_length - 1:self.state_length_each_user, -1] * 1/self.scale_channel
        latest_channel = np.reshape(latest_channel, (-1, 1))

        task_data_size = self.task_data_size_wrt_degrade_level[degact].reshape(-1, 1)

        if self.num_user == 1:
            bandact = np.ones((1,))
        else:
            if self.bandact_solver == "cvx":
                bandact, prob_status = self._bandwidth_allocator_cvx(latest_channel, task_data_size)
                # if the problem is not solved optimally
                # we set the reward as None
                if prob_status != cp.OPTIMAL:
                    self.user_channel_index += 1
                    self.user_channel_index = 0 if self.user_channel_index > self.n_epoch - 1 else self.user_channel_index
                    next_channel = self.channel_state[self.user_channel_index, :] * self.scale_channel
                    observed_state[:observed_state.shape[0] - 1:self.state_length_each_user, -1] = next_channel
                    reward = None
                    
                    return reward
                
            elif self.bandact_solver == "dnn":
                cvxopt_para = self.data_normalizer.transform(
                    (np.concatenate((latest_channel, task_data_size), axis=0)).reshape((1, 2 * self.num_user)))
                with torch.no_grad():
                    bandact = self.bandwidth_allocator_dnn(
                        torch.tensor(cvxopt_para, device=self.device).float()).cpu().numpy().reshape((self.num_user,))
            else:
                raise ValueError("BandAlloc solver should be 'cvx' or 'dnn'.")

            if np.sum(bandact) == 0:
                bandact[:] = 1.0 / self.num_user
            else:
                bandact = bandact / np.sum(bandact)

        com_rate = self.wirelcom.compute_rate(bandact=bandact, channel=latest_channel)
        trans_time_users = task_data_size / com_rate
        # trans_time_users[np.where(trans_time_users > 1)] = 1

        # load inference result
        inf_time_users = self.inf_result["inference_time"][self.user_screen_index, degact].reshape(-1, 1)
        deg_time_users = self.inf_result["degradation_time"][self.user_screen_index, degact].reshape(-1, 1)
        inf_confidence_users = self.inf_result["cum_confidence"][self.user_screen_index, degact].reshape(-1, 1)
        acc_users75 = self.inf_result["accuracy_0.75"][self.user_screen_index, degact].reshape(-1, 1)
        acc_users50 = self.inf_result["accuracy_0.5"][self.user_screen_index, degact].reshape(-1, 1)
        inf_confidence = np.mean(inf_confidence_users)
        avg_acc75 = np.sum(acc_users75) / self.num_user
        avg_acc50 = np.sum(acc_users50) / self.num_user
        tot_latency = inf_time_users + trans_time_users + deg_time_users
        avg_latency = np.mean(tot_latency)
        reward = -self.scale_reward * (self.winf * inf_confidence - self.wdelay * avg_latency)

        # update the env state in default
        # however, when we use CD method which iteratively evaluates degact actions under the same env state, 
        # we must set env_update=false to keep user_screen_index and user_channel_index constant.
        if env_state_update:
            # if user index overflows (greater than the total number of task data), then we set user_xxxx_index = 0
            # this is often imposible since we limit it as self.sample_index_upper_bound
            self.user_screen_index += 1
            self.user_channel_index += 1
            self.user_screen_index[self.user_screen_index > self.max_num_task_data - 1] = 0
            self.user_channel_index = 0 if self.user_channel_index > self.n_epoch - 1 else self.user_channel_index

            '''
            The system combines the last action a_{t-1} = {degact_{t-1}, bandact_{t-1}},
            observed result {confidence{t-1}, delay{t-1}},
            and next channel state h_t as the new system state s_t.
            Then, the observed state S_{t::}, with length self.his_length, 
            is updated by poping out the oldest state and pushing in s_t,
            based on which the actor produces new action degact_t and afterwards bandact_t 
            '''
            # we scaling the channel state by self.scale_channel to boost dnn convergence
            next_channel = self.channel_state[self.user_channel_index, :] * self.scale_channel
            new_state = np.zeros((self.num_user * self.state_length_each_user + 1, 1))
            new_state[:self.total_state_length - 1:self.state_length_each_user, 0] = next_channel
            new_state[1:self.total_state_length - 1:self.state_length_each_user, 0] = degact
            new_state[2:self.total_state_length - 1:self.state_length_each_user, 0] = bandact
            new_state[3:self.total_state_length - 1:self.state_length_each_user, 0] = inf_confidence_users.squeeze()
            new_state[4:self.total_state_length - 1:self.state_length_each_user, 0] = tot_latency.squeeze()
            new_state[-1, 0] = reward

            new_observed_state = np.concatenate((observed_state[:, 1:], new_state), axis=1)
            
            # update the env state here
            self.observed_state = new_observed_state

            # result record
            self.his_state_recorder = np.concatenate((self.his_state_recorder, new_state), axis=1)
            reward_elements = {'inf_time_users': inf_time_users,
                            'trans_time_users': trans_time_users,
                            'deg_time_users': deg_time_users,
                            'acc_users75': acc_users75,
                            'acc_users50': acc_users50,
                            'inf_confidence': inf_confidence_users}

            self.reward_elements_recorder.append(reward_elements)
            self.acc_recoder.append({'avg_acc75': avg_acc75, 'avg_acc50': avg_acc50})
            self.inf_confidence_recoder.append(inf_confidence)
            self.avg_latency_recoder.append(avg_latency)
            self.tot_latency_recoder.append(tot_latency)
            self.user_screen_index_recoder.append(deepcopy(self.user_screen_index))
            self.user_channel_index_recoder.append(deepcopy(self.user_channel_index))

        return reward

    def _bandwidth_allocator_cvx(self, latest_channel, task_data_size, verbose=False):
        scale_w = 1e-10
        scale_h = 1e-10
        tau = cp.Variable(shape=self.num_user)
        b = cp.Variable(shape=self.num_user)
        bw = self.wirelcom.bw
        p = self.wirelcom.p
        n0 = self.wirelcom.n0

        h = latest_channel
        l = task_data_size

        objective = cp.Minimize(cp.sum(tau))
        constraints = []
        # cp.kl_div(x, y) = xlog(x/y)-x+y is used here to compute log(1+ph/(bw*b*n0))
        for k in range(self.num_user):
            constraints += [
                math.log(2) * l[k] * cp.inv_pos(tau[k])
                <= -1 / scale_w * cp.kl_div(scale_w * bw * b[k], scale_h * bw * b[k] + scale_h * h[k] * p / n0)
                + scale_h / scale_w * h[k] * p / n0 + (scale_h - scale_w) / scale_w * bw * b[k] + math.log(
                    scale_w / scale_h),
                b[k] >= 0, b[k] <= 1,
                tau[k] >= 0, ]
        constraints += [cp.sum(b) <= 1, ]

        prob = cp.Problem(objective, constraints)
        prob.solve(solver='MOSEK', verbose=verbose)

        return b.value, prob.status

    def _load_paras_of_bandwidth_allocator_dnn(self):
        self.bandwidth_allocator_dnn.to(self.device)
        try:
            self.data_manager.cp_loader(network=self.bandwidth_allocator_dnn, filename=self.cvx_cp_filename)
            self.data_normalizer = self.data_manager.data_loader(filename=self.cvx_datanorm_filename,
                                                                 filepath=self.data_manager.public_cp_path)
        except FileNotFoundError:
            self._train_bandallocnet(network=self.bandwidth_allocator_dnn)

    def _train_bandallocnet(self, network: torch.nn.Module):
        criterion = torch.nn.SmoothL1Loss()
        optimizer = optim.Adam(network.parameters(), lr=0.001)
        
        data = self.data_manager.data_loader(filename=self.cvx_train_data_filename)

        train_inputs = data['cvx_inputs'][:39000, :]
        train_labels = data['bandact'][ :39000, :]
        val_inputs = data['cvx_inputs'][39000:40000, :]
        val_labels = data['bandact'][39000:40000, :]

        train_inputs = self.data_normalizer.fit_transform(train_inputs)
        self.data_manager.data_saver(mydata=self.data_normalizer, 
                                     filename=self.cvx_datanorm_filename, 
                                     filepath=self.data_manager.public_cp_path)
        val_inputs = self.data_normalizer.transform(val_inputs)

        tensor_x = torch.Tensor(train_inputs)
        tensor_y = torch.Tensor(train_labels)
        train_dataset = TensorDataset(tensor_x, tensor_y)
        train_dataloader = DataLoader(train_dataset, batch_size=128, shuffle=True)
        tensor_xv = torch.Tensor(val_inputs)
        tensor_yv = torch.Tensor(val_labels)
        val_dataset = TensorDataset(tensor_xv, tensor_yv)
        val_dataloader = DataLoader(val_dataset, batch_size=128, shuffle=True)

        for epoch in range(1):  # loop over the dataset multiple times
            running_loss = 0.0
            for i, data in enumerate(train_dataloader, 0):
                inputs, labels = data
                optimizer.zero_grad()
                outputs = network(inputs.to(self.device))
                loss = criterion(outputs, labels.to(self.device))
                loss.backward()
                optimizer.step()
                # logger statistics
                running_loss += loss.item()
                if i % 10 == 0:  # print every 2000 mini-batches
                    self.logger.log(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 10:.3f}')
                    running_loss = 0.0
                    with torch.no_grad():
                        val_loss = 0.0
                        for j, data_val in enumerate(val_dataloader, 0):
                            inputs_val, labels_val = data_val
                            outputs = network(inputs_val.to(self.device))
                            loss = criterion(outputs, labels_val.to(self.device))
                            val_loss += loss.item()
                    self.logger.log(f'Train cvx, [{epoch + 1}, {i + 1:5d}] val_loss: {val_loss / j:.3f}')
        
        self.data_manager.cp_saver(network=network, filename=self.cvx_cp_filename)
        self.logger.log('Finished Pre-Training of BandAlloc Net.')


class BandAllocNet(nn.Module):
    def __init__(self, **configs):
        super(BandAllocNet, self).__init__()
        self.num_user = configs['num_user']
        self.fc_layers = nn.ModuleList([
            nn.Linear(2 * self.num_user, 128),
            nn.Linear(128, 16),
            nn.Linear(16, self.num_user)
        ])
        self.active = nn.GELU(approximate='tanh')
        self.softmax = nn.Softmax(dim=1)
        self.apply(weights_init_)

    def forward(self, x):
        for layer in self.fc_layers:
            x = self.active(layer(x))
        x = self.softmax(x)
        return x
