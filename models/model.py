import torch
import os
import numpy as np
import math
from datetime import datetime

from models.losses import optimizer, scheduler, criterion
from utils.utils import AvgMeter, softmax


class LAB_OT:
    def __init__(self, **configs):
        self.configs = configs
        self.device = configs['opt']['gpu_ids']
        self.logger = configs['logger']
        self.data_manager = configs['data_manager']
        self.wirelcom = configs['wirelcom']

        self.actor_network = configs['actor_network'].to(self.device)
        self.bo_network = configs['bo_network']

        # result recorder
        self.his_candi_num = []
        self.his_best_action_id = []
        self.his_state = []
        self.his_degact = []
        self.his_bandact = []
        self.his_reward = []
        self.his_loss = []

        self.memory = []
        self.memory_counter = 0
        self.early_stopping = 0
        self.total_epoches = configs['train']['n_epoch']
        self.training_interval = configs['train']['training_interval']
        self.env_reset_interval = configs['train']['env_reset_interval']
        self.sample_batch_size = configs['train']['sample_batch_size']
        self.memory_size = configs['train']['memory_size']
        self.num_user = configs['opt']['model']['objective']['args']['num_user']
        self.num_decision = configs['opt']['model']['objective']['args']['num_decision']
        self.candi_num_init = min(configs['train']['candi_action']['num_init_per_user'] * self.num_user, 
                                  math.ceil(0.5*self.num_decision**self.num_user))
        self.candi_num_update_interval = configs['train']['candi_action']['num_update_interval']
        
        
        self.state_length_each_user = configs['opt']['model']['objective']['args']['state_length_per_user']
        self.input_state_dims_per_user = configs['opt']['model']['actor_network']['args']['input_state_dims_drl_per_user']
        self.scale_reward = configs['opt']['model']['objective']['args']['weight_factors']['scale_reward']

        self.criterion = criterion(args=configs)
        self.optimizer = optimizer(args=configs, network=self.actor_network)
        self.scheduler = scheduler(args=configs, opt=self.optimizer)

        filename = configs['opt']['model']['actor_network']['cp_filename']
        self.cp_filename = filename

        if configs["cp_resume"]:
            epoch_save_checkpoint, min_loss, _ = self.data_manager.cp_loader(network=self.actor_network,
                                                                             filename=self.cp_filename,
                                                                             optimizer=self.optimizer,
                                                                             scheduler=self.scheduler,
                                                                             load_schedule=True,
                                                                             is_result=True)
        else:
            epoch_save_checkpoint = 0
            min_loss = 1e4

        self.start_from_epoch = epoch_save_checkpoint
        self.min_loss = min_loss
        
        # load the optimal result to compute regret
        opt_data_path = self.data_manager.result_data_path
        subdir = 'OptDNN'
        self.opt_result_path = os.path.join(opt_data_path, subdir)
        if os.path.isdir(self.opt_result_path):
            self.opt_reward = self.data_manager.data_loader(filename="reward.pickle", 
                                                            filepath=self.opt_result_path)
        else:
            self.logger.log(f"Warning: Path {self.opt_result_path} does not exist. We skip 'regret' calculation.")
            self.opt_reward = None
        self.regret = []

    def actor(self, observed_state: torch.Tensor, candi_num: int, epoch: int = 0):
        # observed_state is in the shape of input_dims * his_length 
        # we reshape it as 1 * his_length * input_dims as required B * T * input_dims in actor_network
        observed_state = observed_state.unsqueeze(0)
        self.actor_network.eval()
        with torch.no_grad():
            action_pred = self.actor_network(state=observed_state)
        action_pred = action_pred.detach().cpu().numpy()
        candi_degacts_bin, candi_degacts_int = self.candi_action_producer(action_pred=action_pred,
                                                                          candi_num=candi_num)
        # candi_degacts_int is a list of np.ndarray, we need to transform it into tensor
        # the output suggest_degact is a tensor
        candi_degacts_int_tensor = torch.stack([torch.tensor(arr, device=self.device) for arr in candi_degacts_int])
        candi_degacts_bin_tensor = torch.stack([torch.tensor(arr, device=self.device) for arr in candi_degacts_bin])
        
        # suggest actions using the acquisition function
        suggest_degact_int_tensor, suggestion_id, _ = self.bo_network.action_suggest(candi_actions=candi_degacts_int_tensor,
                                                                                  epoch=epoch)
        suggest_degact_bin_tensor = candi_degacts_bin_tensor[suggestion_id]
        return suggest_degact_int_tensor, suggest_degact_bin_tensor, suggestion_id

    def critic(self, degact: torch.Tensor):
        reward = self.bo_network.action_evaluate(action=degact)

        return reward

    def learn(self, observed_state: torch.Tensor, adopted_degact: torch.Tensor, epoch: int):
        self.remember(observed_state=observed_state, adopted_degact=adopted_degact)
        # train the AFT net every "training_interval" steps
        if self.memory_counter % self.training_interval == 0:
            self.actor_network.train()
            train_loss = AvgMeter()
            # Make the gradients zero
            self.optimizer.zero_grad()
            # sample batch memory from all memory
            if self.memory_counter > self.memory_size:
                sample_index = np.random.choice(self.memory_size, size=self.sample_batch_size)
            else:
                sample_index = np.random.choice(self.memory_counter, size=self.sample_batch_size)

            samples = [self.memory[idx] for idx in sample_index]
            observed_states = [sample['observed_state'] for sample in samples]
            adopted_degacts = [sample['adopted_degact'] for sample in samples]
            input_tensor = torch.stack(observed_states).to(self.device)
            label_tensor = torch.stack(adopted_degacts).to(self.device)

            action_pre = self.actor_network(state=input_tensor)
            loss = self.criterion(action_pre, label_tensor.float())
            loss.backward()
            self.optimizer.step()
            train_loss.update(loss.item(), n=action_pre.size(0))
            self.his_loss.append(train_loss.avg)
            self.logger.log('Epoch {}, training BCE loss {}'.format(epoch, train_loss.avg))

            # Save the model every N epoches
            if train_loss.avg < self.min_loss:
                self.min_loss = train_loss.avg
                self.early_stopping = 0
                self.data_manager.cp_saver(network=self.actor_network, epoch=epoch, min_loss=self.min_loss,
                                           optimizer=self.optimizer, scheduler=self.scheduler,
                                           filename=self.cp_filename, is_result=True)
                self.logger.log('Latest drl checkpoint at epoch {} with training loss {}'.format(epoch, self.min_loss))
            else:
                self.early_stopping += 1
        
        # reset the environment every env_reset_interval epoches
        if self.env_reset_interval is not None and epoch > 0 and epoch % self.env_reset_interval == 0:
            self.bo_network.objective.env_reset()

    def run(self):
        self.logger.log(f'------------------{datetime.now()} {self.__class__.__name__} start ------------------')
        candi_num = self.candi_num_init
        epoch = 0
        while epoch < self.total_epoches:
            # TODO: we consider a warm-up strategy: we use CD to optimize the acq_func in the first n epoches
            
            # we consider an adaptive candi_num K
            if self.candi_num_update_interval is not None and epoch > 0 and epoch % self.candi_num_update_interval == 0:
                if self.candi_num_update_interval > 1:
                    max_k = max(self.his_best_action_id[-self.candi_num_update_interval:-1]) + 1
                else:
                    max_k = self.his_best_action_id[-1] + 1
                candi_num = min(max_k + 1, self.candi_num_init)
            # record the history candi_num K's in every epoch
            self.his_candi_num.append(candi_num)

            current_state_ndarry = self.bo_network.objective.observed_state
            
            # we use only the first 'self.input_state_dims_per_user' dims as the input of actor network
            n = self.state_length_each_user  # 5
            k = self.num_user                # number of users
            m = current_state_ndarry.shape[1]  # history length (time steps)
            input_dims = self.input_state_dims_per_user  # number of state dims to extract
            
            if input_dims < n:
                # Extract all user states except the last reward row
                user_states = current_state_ndarry[:-1, :]  # shape: (n*k, m)
                # Reshape to (num_users, state_len_per_user, time_steps)
                user_states_reshaped = user_states.reshape(k, n, m)  # shape: (k, n, m)
                # Take first input_dims dims for each user, shape: (k, 3, m)
                extracted_states = user_states_reshaped[:, :input_dims, :]
                # Transpose and reshape to (input_dims*k, m), interleaving user dims
                reshaped_extracted_states = extracted_states.reshape(input_dims * k, m)
                # Extract reward row, shape: (1, m)
                reward = current_state_ndarry[-1:, :]
                # Concatenate states and reward
                actor_state_ndarray = np.concatenate([reshaped_extracted_states, reward], axis=0)
            else:
                actor_state_ndarray = current_state_ndarry

            actor_state_tensor = torch.tensor(actor_state_ndarray, device=self.device)
            # suggest_degact (tensor) is the current suggested degradation action under observed system state
            suggest_degact_int_tensor, suggest_degact_bin_tensor, suggestion_id = self.actor(
                observed_state=actor_state_tensor,
                candi_num=candi_num,
                epoch=epoch)
            # evaluate suggest_degact and obtain reward (tensor)
            reward = self.critic(degact=suggest_degact_int_tensor)

            # when we use cvx to solve the bandwidth allocation
            # it could result in non optimal solving status
            # in this case, reward = None and is discard
            if reward is not None:
                # observed_state is updated automatically after implement critic module
                next_state = self.bo_network.objective.observed_state
        
                # degact should have same value with suggest_degact. degact and bandact are np.ndarray
                degact = next_state[1::self.state_length_each_user, -1]
                bandact = next_state[2::self.state_length_each_user, -1]

                self.his_degact.append(degact)
                self.his_bandact.append(bandact)
                # we do -self.scale_reward*reward in objective, so here we do the reverse.
                reward = -1/self.scale_reward*reward.detach().cpu().numpy()
                if self.opt_reward is not None:
                    regret = self.opt_reward[epoch] - reward
                    self.regret.append(regret)
                    self.logger.log(f'{self.__class__.__name__}:epoch={epoch}, act_drl={degact}, reward={reward}, opt_gap={regret}')
                else:
                    self.logger.log(f'{self.__class__.__name__}:epoch={epoch}, act_drl={degact}, reward={reward}. Please run OptDNN/OptCVX first to calculate opt_gap.')
                self.his_reward.append(reward)
                self.his_state.append(current_state_ndarry)
                self.his_best_action_id.append(suggestion_id)

                # update the AFT network
                self.learn(observed_state=actor_state_tensor, adopted_degact=suggest_degact_bin_tensor, epoch=epoch)
                epoch += 1
        self.result_saver()
        self.logger.log(f'------------------{datetime.now()} {self.__class__.__name__} finished---------------------\n')

    # auxiliar functions
    def result_saver(self):
        self.bo_network.save_bo_data()
                
        suffix_method_name = self.configs["opt"]["model"]["which_model"]["name"][1]
        suffix_json_name = os.path.splitext(self.configs["opt"]["config_file"])[0]
        suffix = os.path.join(suffix_method_name, suffix_json_name)
        
        save_dicts = {
            'candi_num': self.his_candi_num,
            'best_action_id': self.his_best_action_id,
            'loss': self.his_loss,
            'degact': self.his_degact,
            'bandact': self.his_bandact,
            'reward': self.his_reward,
            'regret': self.regret,
            'state': self.bo_network.objective.his_state_recorder,
            'acc': self.bo_network.objective.acc_recoder,
            'inf_confidence': self.bo_network.objective.inf_confidence_recoder,
            'avg_delay': self.bo_network.objective.avg_latency_recoder,
            'total_delay': self.bo_network.objective.tot_latency_recoder,
            'reward_elements': self.bo_network.objective.reward_elements_recorder,
            'user_screen_index': self.bo_network.objective.user_screen_index_recoder,
            'user_channel_index': self.bo_network.objective.user_channel_index_recoder
        }

        for key, data in save_dicts.items():
            filename = self.configs['results']['name'][key]
            self.data_manager.data_saver(mydata=data, filename=filename, suffix=suffix, is_result=True)

    def candi_action_producer(self, action_pred: np.ndarray, candi_num: int = 1):
        action_list = []
        action_dimension = self.num_user * self.num_decision
        # produce the first action based on the DNN output
        candi_action = np.zeros(action_dimension)
        for i in range(self.num_user):
            # select the i-th part from action_pred to determine the splitting decision of user i
            action_i = action_pred[i * self.num_decision:(i + 1) * self.num_decision]
            idx_1 = np.argmax(action_i)
            candi_action[i * self.num_decision:(i + 1) * self.num_decision][idx_1] = 1
        action_list.append(np.copy(candi_action))

        # Using sigmoid function to produce the rest NumWD-1 noise-free action
        num_action_noise_free = 0
        noise_free_candi_num = np.ceil(candi_num / 2) - 1
        while num_action_noise_free < noise_free_candi_num:
            candi_action = np.zeros(action_dimension)
            for i in range(self.num_user):
                action_pred_user_i = action_pred[i * self.num_decision:(i + 1) * self.num_decision]
                idx_1_loc = LAB_OT.get_rand_action_id(m_i=action_pred_user_i)
                candi_action[i * self.num_decision:(i + 1) * self.num_decision][idx_1_loc] = 1
            # avoid duplicates in m_list
            if action_list and (action_list == candi_action).all(1).any():
                # If m_list is not empty and m_candi exists in m_list
                pass
            else:
                action_list.append(np.copy(candi_action))
                num_action_noise_free += 1

        # produce the rest noise-added actions
        num_action_noisy = 0
        noisy_candi_num = candi_num - noise_free_candi_num - 1
        while num_action_noisy < noisy_candi_num:
            candi_action = np.zeros(action_dimension)
            # add gaussian noise to the DNN output to produce the other k-1 actions
            action_noisy = action_pred + np.random.normal(0, 1, action_dimension)
            for i in range(self.num_user):
                # normalize m_active value
                action_pred_user_i = action_noisy[i * self.num_decision:(i + 1) * self.num_decision]
                idx_1_loc = LAB_OT.get_rand_action_id(m_i=action_pred_user_i)
                candi_action[i * self.num_decision:(i + 1) * self.num_decision][idx_1_loc] = 1

            # avoid duplicates in m_list
            if action_list and (action_list == candi_action).all(1).any():
                # If m_list is not empty and m_candi exists in m_list
                pass
            else:
                action_list.append(np.copy(candi_action))
                num_action_noisy += 1

        # sort the action based on the distance to the action produced by DNN
        bianry_action_list = self.action_sort(m_list=action_list)
        int_actoin_list = self.bina_to_inta(bianry_action_list)

        return bianry_action_list, int_actoin_list

    @staticmethod
    def get_rand_action_id(m_i: np.ndarray):
        # normalize m value.
        action_prob = softmax(m_i)
        # calculate the cdf of m
        action_cdf = np.cumsum(action_prob)
        # the last item in np.cumsum() is not strict "1". We need to modify it.
        action_cdf[-1] = 1.0
        # produce a unniform random variable to decide the location of "1"
        rand_prob = np.random.uniform(0, 1, 1)
        # idx_selected = np.where(np.sort(np.append(action_cdf,rand_prob))==rand_prob)
        idx_1_loc = np.searchsorted(action_cdf, rand_prob, side='right')

        return idx_1_loc

    def action_sort(self, m_list: list):
        # This function sorts the action in the m_list 
        # based on the distance to the DNN action m, from the nereast to the farthest
        # Because the adaptive-K method is designed based on the optimal index of action
        # As iteration proceed, the output of DNN should be improved
        # The optimal action should be near the output
        # Therefore, the purpose of this function is to faciliate the adaptive-K method in the algorithm
        # sqd = ((m_list - m)**2).sum(1)
        # idx = np.argsort(sqd)
        # m_list_sorted = np.array(m_list)[idx]
        # return m_list_sorted

        m_trans = self.bina_to_inta(m_list)
        # for mc in m_list:
        #     m_trans.append(self.bina_to_inta(mc))
        sqd = ((np.array(m_trans) - np.array(m_trans[0])) ** 2).sum(1)
        idx = np.argsort(sqd)
        m_list_sorted = np.array(m_list)[idx]
        return m_list_sorted

    def bina_to_inta(self, m: list):
        # translate the result produced by COM to splitting decision
        m_trans = []
        for sub_m in m:
            sub_m_trans = []
            for i in range(self.num_user):
                split_point = np.argmax(sub_m[i * self.num_decision:(i + 1) * self.num_decision] == 1)
                sub_m_trans.append(split_point)
            m_trans.append(sub_m_trans)
        return np.array(m_trans)

    def remember(self, observed_state: torch.Tensor, adopted_degact: torch.Tensor):
        if self.memory_counter <= self.memory_size:
            self.memory.append({"observed_state": observed_state.clone(), "adopted_degact": adopted_degact.clone()})
        else:
            # replace the old memory with new memory
            idx = self.memory_counter % self.memory_size
            self.memory[idx] = {"observed_state": observed_state.clone(), "adopted_degact": adopted_degact.clone()}
        self.memory_counter += 1


class LAB(LAB_OT):
    pass


class LAB_X(LAB_OT):
    pass
