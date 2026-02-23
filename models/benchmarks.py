import os
from datetime import datetime
import itertools
from itertools import islice

import numpy as np
import torch

from models.losses import optimizer, scheduler, criterion
from utils.utils import AvgMeter, softmax
   

class OptCVX:
    def __init__(self, **configs):
        self.configs = configs
        self.device = configs['opt']['gpu_ids']
        self.logger = configs['logger']
        self.data_manager = configs['data_manager']
        self.bo_network = configs['bo_network']

        # result recorder
        self.his_state = []
        self.his_degact = []
        self.his_bandact = []
        self.his_reward = []
        
        self.total_epoches = configs['train']['n_epoch']
        self.num_user = configs['opt']['model']['objective']['args']['num_user']
        self.num_decision = configs['opt']['model']['objective']['args']['num_decision']
        self.all_dec_combinations = np.array(list(itertools.product(range(self.num_decision), repeat=self.num_user)))
        self.state_length_each_user = configs['opt']['model']['objective']['args']['state_length_per_user']
        
        self.scale_reward = configs['opt']['model']['objective']['args']['weight_factors']['scale_reward']

        bandall_solver = configs['opt']['model']['objective']['args']['BandAlloc']['solver']

        if self.__class__.__name__ == 'OptCVX' and bandall_solver != 'cvx':
            raise ValueError("bandall_solver must be 'cvx' for OptCVX class")     

    def critic(self, degact: torch.Tensor, env_state_update: bool=True):
        # The env state is updated in default
        # To prevent env state update, set env_state_update=False
        reward = self.bo_network.action_evaluate(action=degact, env_state_update=env_state_update)

        return reward

    def run(self):
        self.logger.log(f'------------------{datetime.now()} {self.__class__.__name__} start ------------------')
        
        epoch = 0
        while epoch < self.total_epoches:
            # we run CD below to obtain the optimal degact that maximizing the objective function
            # Initialize a random or a determined degradation decision  
            # degact = np.random.randint(low = 0, high = mem.NumSD, size = mem.NumWD)
            degact = np.array(self.num_decision)-1
            
            reward_list = []
            degact_list = []
            
            for degact in self.all_dec_combinations:
                reward = self.critic(degact=degact, env_state_update=False)
                if reward is not None:
                    reward_numpy = reward.detach().cpu().numpy()
                    reward_list.append(reward_numpy)
                    degact_list.append(np.copy(degact))
            
            reward_opt = min(reward_list)
            degact_opt = np.copy(degact_list[reward_list.index(reward_opt)])
            
            # evaluate suggest_degact and obtain reward (tensor), the observed_state is updtated in default
            suggest_degact_int_tensor = torch.tensor(degact_opt, device=self.device)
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
                self.his_reward.append(-1/self.scale_reward*reward.detach().cpu().numpy())
                epoch += 1
            
            if epoch % 100 == 0:
                print(f'epoch:{epoch}')

        self.result_saver()
        self.logger.log(f'------------------{datetime.now()} {self.__class__.__name__} finished---------------------\n')

    # auxiliar functions
    def result_saver(self):
        
        suffix = self.configs["opt"]["model"]["which_model"]["name"][1]
        
        save_dicts = {
            'degact': self.his_degact,
            'bandact': self.his_bandact,
            'reward': self.his_reward,
            'state': self.bo_network.objective.his_state_recorder,
            'acc': self.bo_network.objective.acc_recoder,
            'inf_confidence': self.bo_network.objective.inf_confidence_recoder,
            'avg_delay': self.bo_network.objective.avg_latency_recoder,
            'total_delay': self.bo_network.objective.tot_latency_recoder,
            'reward_elements': self.bo_network.objective.reward_elements_recorder,
            'user_screen_index': self.bo_network.objective.user_screen_index_recoder,
            'user_channel_index': self.bo_network.objective.user_channel_index_recoder,
        }

        for key, data in save_dicts.items():
            filename = self.configs['results']['name'][key]
            self.data_manager.data_saver(mydata=data, filename=filename, suffix=suffix, is_result=True)
        

class OptDNN(OptCVX):
    pass


class ExSearchAcq:    
    def __init__(self, **configs):
        self.configs = configs
        self.device = configs['opt']['gpu_ids']
        self.logger = configs['logger']
        self.data_manager = configs['data_manager']

        opt_data_path = self.data_manager.result_data_path
        self.seed = configs['opt']['seed']
        subdir = 'OptDNN'
        
        self.opt_result_path = os.path.join(opt_data_path, subdir)
        if os.path.isdir(self.opt_result_path):
            self.opt_reward = self.data_manager.data_loader(filename="reward.pickle", 
                                                            filepath=self.opt_result_path)
        else:
            self.logger.log(f"Warning: Path {self.opt_result_path} does not exist. We skip 'regret' calculation.")
            self.opt_reward = None
        
        self.bo_network = configs['bo_network']

        # result recorder
        self.his_degact = []
        self.his_bandact = []
        self.his_reward = []
        self.regret = []
        
        self.total_epoches = configs['train']['n_epoch']
        self.num_user = configs['opt']['model']['objective']['args']['num_user']
        self.num_decision = configs['opt']['model']['objective']['args']['num_decision']
        self.all_dec_combinations = np.array(list(itertools.product(range(self.num_decision), repeat=self.num_user)))
        self.state_length_each_user = configs['opt']['model']['objective']['args']['state_length_per_user']
        
        self.total_state_length = self.num_user * self.state_length_each_user + 1
        
        self.scale_reward = configs['opt']['model']['objective']['args']['weight_factors']['scale_reward']
        
    def critic(self, action: torch.Tensor, env_state_update: bool=True):
        # the env state is updated in default
        # if we want to prevent env state update, set env_state_update=False
        reward = self.bo_network.action_evaluate(action=action, env_state_update=env_state_update)

        return reward

    def run(self):
        self.logger.log(f'------------------{datetime.now()} {self.__class__.__name__} Starts---------------------\n')
        epoch = 0
        while epoch < self.total_epoches:

            # '''
            # We can use action_suggest to obtain the act_opt directly: self.bo_network.action_suggest(candi_actions=all_combinations, epoch=epoch)
            # However, the combinations is huge when num_user is large, e.g., num_user = 7, leading to 4^7=16384
            # When implementing ExSearchAcq, this requires about 20GB RAM storage. 
            # To deal with this problem, we can optionally use itertool and sperate "all_combinations" into sereral chunks with each of 1024
            # '''
            # max_acq_value = -1e5
            # all_dec_combinations_iter = itertools.product(range(self.num_decision), repeat=self.num_user)
            # act_chunk_size = 1024
            # while True:
            #     act_chunk = list(islice(all_dec_combinations_iter, act_chunk_size))
            #     if not act_chunk:
            #         break
            #     acts_input = torch.tensor(act_chunk, device=self.device)
            #     act_candidate, _, acq_value = self.bo_network.action_suggest(candi_actions=acts_input, epoch=epoch)
            #     if acq_value > max_acq_value:
            #         max_acq_value = acq_value
            #         suggest_act_int_tensor = act_candidate

            suggest_act_int_tensor, _, _ = self.bo_network.action_suggest(candi_actions=self.all_dec_combinations, epoch=epoch)
            act_opt = suggest_act_int_tensor.detach().cpu().numpy()

            # evaluate suggest_degact and obtain reward (tensor), the observed_state is updtated after critic process
            reward = self.critic(action=suggest_act_int_tensor)
            
            # test_degact = torch.tensor([[2,3,2]], device=self.device)
            # reward_test = self.critic(degact=test_degact, env_state_update=False)
            # reward_test = -1/self.scale_reward*reward_test.detach().cpu().numpy()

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
                reward = reward.detach().cpu().numpy()
                reward = -1/self.scale_reward*reward
                if self.opt_reward is not None:
                    self.regret.append(self.opt_reward[epoch] - reward)
                    self.logger.log('ExSearchAcq: epoch={}, act_opt={}, reward={}, regret={}'.format(epoch, act_opt, reward, self.opt_reward[epoch] - reward))
                else:
                    self.logger.log('ExSearchAcq: epoch={}, act_opt={}, reward={}, regret=None'.format(epoch, act_opt, reward))
                # we do -self.scale_reward*reward in objective, so here we do the reverse.
                self.his_reward.append(reward)
                epoch += 1

        self.result_saver()
          
        # self.result_saver()
        self.logger.log(f'------------------{datetime.now()} {self.__class__.__name__} finished---------------------\n')

    # auxiliar functions
    def result_saver(self):
        
        self.bo_network.save_bo_data()
        
        suffix_method_name = self.configs["opt"]["model"]["which_model"]["name"][1]
        suffix_json_name = os.path.splitext(self.configs["opt"]["config_file"])[0]
        suffix = os.path.join(suffix_method_name, suffix_json_name)
        
        save_dicts = {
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
            'user_channel_index': self.bo_network.objective.user_channel_index_recoder,
        }

        for key, data in save_dicts.items():
            filename = self.configs['results']['name'][key]
            self.data_manager.data_saver(mydata=data, filename=filename, suffix=suffix, is_result=True)
    

class DelayObli:
    def __init__(self, **configs):
        self.configs = configs
        self.device = configs['opt']['gpu_ids']
        self.logger = configs['logger']
        self.data_manager = configs['data_manager']

        opt_data_path = self.data_manager.result_data_path
        self.seed = configs['opt']['seed']
        subdir = 'OptDNN'
        
        self.opt_result_path = os.path.join(opt_data_path, subdir)
        if os.path.isdir(self.opt_result_path):
            self.opt_reward = self.data_manager.data_loader(filename="reward.pickle", 
                                                            filepath=self.opt_result_path)
        else:
            self.logger.log(f"Warning: Path {self.opt_result_path} does not exist. We skip 'regret' calculation.")
            self.opt_reward = None
        
        self.bo_network = configs['bo_network']

        # result recorder
        self.his_degact = []
        self.his_bandact = []
        self.his_reward = []
        self.regret = []
        
        self.total_epoches = configs['train']['n_epoch']
        self.num_user = configs['opt']['model']['objective']['args']['num_user']
        self.num_decision = configs['opt']['model']['objective']['args']['num_decision']
        self.state_length_each_user = configs['opt']['model']['objective']['args']['state_length_per_user']
        
        self.total_state_length = self.num_user * self.state_length_each_user + 1
        
        self.scale_reward = configs['opt']['model']['objective']['args']['weight_factors']['scale_reward']
        
    def critic(self, action: torch.Tensor, env_state_update: bool=True):
        # the env state is updated in default
        # if we want to prevent env state update, set env_state_update=False
        reward = self.bo_network.action_evaluate(action=action, env_state_update=env_state_update)

        return reward

    def run(self):
        self.logger.log(f'------------------{datetime.now()} {self.__class__.__name__} Starts---------------------\n')
        epoch = 0
        while epoch < self.total_epoches:
            # DelayObli always use [0,0,0] as the optimal degact that maximizing the acq function
            # Initialize a random or a determined degradation decision  
            # degact = np.random.randint(low = 0, high = mem.NumSD, size = mem.NumWD)
            act_opt = np.zeros(self.num_user, dtype=int)
            
            suggest_act_int_tensor = torch.tensor(act_opt, device=self.device)
            
            # evaluate suggest_degact and obtain reward (tensor), the observed_state is updtated after critic process
            reward = self.critic(action=suggest_act_int_tensor)
            
            # test_degact = torch.tensor([[2,3,2]], device=self.device)
            # reward_test = self.critic(degact=test_degact, env_state_update=False)
            # reward_test = -1/self.scale_reward*reward_test.detach().cpu().numpy()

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
                reward = -1/self.scale_reward*reward.detach().cpu().numpy()
                if self.opt_reward is not None:
                    self.regret.append(self.opt_reward[epoch] - reward)
                    self.logger.log('DelayObli: epoch={}, act_opt={}, reward={}, regret={}'.format(epoch, act_opt, reward, self.opt_reward[epoch] - reward))
                else:
                    self.logger.log('DelayObli: epoch={}, act_opt={}, reward={}, regret=None'.format(epoch, act_opt, reward))
                # we do -self.scale_reward*reward in objective, so here we do the reverse.
                self.his_reward.append(reward)
                epoch += 1
            
        self.result_saver()            
        self.logger.log(f'------------------{datetime.now()} {self.__class__.__name__} finished---------------------\n')

    # auxiliar functions
    def result_saver(self):

        suffix = self.configs["opt"]["model"]["which_model"]["name"][1]
        
        save_dicts = {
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
            'user_channel_index': self.bo_network.objective.user_channel_index_recoder,
        }

        for key, data in save_dicts.items():
            filename = self.configs['results']['name'][key]
            self.data_manager.data_saver(mydata=data, filename=filename, suffix=suffix, is_result=True)


class DelayMin:
    def __init__(self, **configs):
        self.configs = configs
        self.device = configs['opt']['gpu_ids']
        self.logger = configs['logger']
        self.data_manager = configs['data_manager']

        opt_data_path = self.data_manager.result_data_path
        self.seed = configs['opt']['seed']
        subdir = 'OptDNN'
        
        self.opt_result_path = os.path.join(opt_data_path, subdir)
        if os.path.isdir(self.opt_result_path):
            self.opt_reward = self.data_manager.data_loader(filename="reward.pickle", 
                                                            filepath=self.opt_result_path)
        else:
            self.logger.log(f"Warning: Path {self.opt_result_path} does not exist. We skip 'regret' calculation.")
            self.opt_reward = None
        
        self.bo_network = configs['bo_network']

        # result recorder
        self.his_degact = []
        self.his_bandact = []
        self.his_reward = []
        self.regret = []
        
        self.total_epoches = configs['train']['n_epoch']
        self.num_user = configs['opt']['model']['objective']['args']['num_user']
        self.num_decision = configs['opt']['model']['objective']['args']['num_decision']
        self.state_length_each_user = configs['opt']['model']['objective']['args']['state_length_per_user']
        
        self.total_state_length = self.num_user * self.state_length_each_user + 1
        
        self.scale_reward = configs['opt']['model']['objective']['args']['weight_factors']['scale_reward']
        
    def critic(self, action: torch.Tensor, env_state_update: bool=True):
        # the env state is updated in default
        # if we want to prevent env state update, set env_state_update=False
        reward = self.bo_network.action_evaluate(action=action, env_state_update=env_state_update)

        return reward

    def run(self):
        self.logger.log(f'------------------{datetime.now()} {self.__class__.__name__} Starts---------------------\n')
        epoch = 0
        while epoch < self.total_epoches:
            # DelayObli always use [0,0,0] as the optimal degact that maximizing the acq function
            # Initialize a random or a determined degradation decision  
            # degact = np.random.randint(low = 0, high = mem.NumSD, size = mem.NumWD)
            act_opt = np.ones(self.num_user, dtype=int)*(self.num_decision-1)
            
            suggest_act_int_tensor = torch.tensor(act_opt, device=self.device)
            
            # evaluate suggest_degact and obtain reward (tensor), the observed_state is updtated after critic process
            reward = self.critic(action=suggest_act_int_tensor)
            
            # test_degact = torch.tensor([[2,3,2]], device=self.device)
            # reward_test = self.critic(degact=test_degact, env_state_update=False)
            # reward_test = -1/self.scale_reward*reward_test.detach().cpu().numpy()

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
                reward = -1/self.scale_reward*reward.detach().cpu().numpy()
                if self.opt_reward is not None:
                    self.regret.append(self.opt_reward[epoch] - reward)
                    self.logger.log('DelayMin: epoch={}, act={}, reward={}, regret={}'.format(epoch, act_opt, reward, self.opt_reward[epoch] - reward))
                else:
                    self.logger.log('DelayMin: epoch={}, act={}, reward={}, regret=None'.format(epoch, act_opt, reward))
                # we do -self.scale_reward*reward in objective, so here we do the reverse.
                self.his_reward.append(reward)
                epoch += 1
            
        self.result_saver()
        self.logger.log(f'------------------{datetime.now()} {self.__class__.__name__} finished---------------------\n')

    # auxiliar functions
    def result_saver(self):

        suffix = self.configs["opt"]["model"]["which_model"]["name"][1]
        
        save_dicts = {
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
            'user_channel_index': self.bo_network.objective.user_channel_index_recoder,
        }

        for key, data in save_dicts.items():
            filename = self.configs['results']['name'][key]
            self.data_manager.data_saver(mydata=data, filename=filename, suffix=suffix, is_result=True)         
            

class DBAG:
    def __init__(self, **configs):
        self.configs = configs
        self.device = configs['opt']['gpu_ids']
        self.logger = configs['logger']
        self.data_manager = configs['data_manager']
        self.bo_network = configs['bo_network']

        # result recorder
        self.his_state = []
        self.his_degact = []
        self.his_bandact = []
        self.his_reward = []
        self.his_loss = []
        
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
        
        self.total_epoches = configs['train']['n_epoch']
        self.num_user = configs['opt']['model']['objective']['args']['num_user']
        self.num_decision = configs['opt']['model']['objective']['args']['num_decision']
        
        self.state_length_each_user = configs['opt']['model']['objective']['args']['state_length_per_user']
        self.his_length = self.bo_network.objective.his_length
        
        self.scale_reward = configs['opt']['model']['objective']['args']['weight_factors']['scale_reward']
        
        #------------------------------------ params for DBAG -------------------------------------------#
        params = {
            'env_name': "HalfCheetah-v2", 'policy': "Gaussian", 'eval': True, 'gamma': 0.6,
            'tau': 0.005, 'alr': 0.00025, 'clr': 0.0025, 'alpha': 0.2, 'automatic_entropy_tuning': True,
            'seed': 1, 'batch_size': 256, 'num_steps': self.total_epoches, 'hidden_size': 256, 'updates_per_step': 1,
            'start_steps': 2000, 'target_update_interval': 1, 'replay_size': 1024, 'device': self.device,
            'history_length': self.his_length, 'num_header': 4, 'num_layer': 1,
            'dataset': 'SelfDriving', 'user': self.num_user, 'maxep': 300, 'eta': 0.6, 'embedding_size': 128,
            'drop': 0.5, 'rat': 0.01, 'nstep': 3, 'alpha_lr': 0.01, 'layers': 1,
        }

        from types import SimpleNamespace
        from DBAG.sac_framework import SAC

        def dict_to_namespace(d):
            if not isinstance(d, dict):
                return d
            return SimpleNamespace(**{k: dict_to_namespace(v) for k, v in d.items()})
        self.dbag_args = dict_to_namespace(params)
        inputsize = (self.num_user * self.state_length_each_user + 1) * self.his_length 
        action_space = np.full((self.num_user,), self.num_decision)
        self.agent = SAC(inputsize, action_space, self.dbag_args)

    def critic(self, degact: torch.Tensor, env_state_update: bool=True):
        # The env state is updated in default
        # To prevent env state update, set env_state_update=False
        reward = self.bo_network.action_evaluate(action=degact, env_state_update=env_state_update)

        return reward

    def run(self):
        self.logger.log(f'------------------{datetime.now()} {self.__class__.__name__} start ------------------')
        
        epoch = 0
        START_RANDACT_STEPS = self.dbag_args.start_steps
        MAX_EP_STEP = self.dbag_args.maxep
        while epoch < self.total_epoches:
            
            episode_steps = 0
            done = False
            reset_flag = 1
            while not done:
                current_state_ndarry = self.bo_network.objective.observed_state

                if START_RANDACT_STEPS > epoch:
                    #action = env.action_space.sample()  # Sample random action
                    if np.random.rand() < 1.0 / np.sqrt(np.sqrt(epoch+1)):
                        action = np.random.randint(0, self.num_decision, size=self.num_user)
                    else:
                        action = self.agent.select_action(current_state_ndarry)
                else:
                    action = self.agent.select_action(current_state_ndarry)  # Sample action from policy
                    if reset_flag == 1:
                        self.agent.alpha_reset(self.dbag_args)
                        reset_flag = 0
                    if epoch == self.total_epoches - 2000:
                        self.agent.alpha_zeros(self.dbag_args)
                if epoch > self.dbag_args.batch_size:  
                    critic_1_loss, critic_2_loss, policy_loss, ent_loss, alpha = self.agent.update_parameters(self.dbag_args.batch_size, epoch)
                    
                    loss_elements = {'critic_1_loss': critic_1_loss,
                                    'critic_2_loss': critic_2_loss,
                                    'policy_loss': policy_loss,
                                    'ent_loss': ent_loss,
                                    'alpha': alpha,}
                    self.his_loss.append(loss_elements)

                action = np.floor(action*0.999999).astype(int)
                reward = self.critic(degact=action)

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
                        self.logger.log(f'{self.__class__.__name__}:epoch={epoch}, act_drl={degact}, reward={reward}, regret={regret}')
                    else:
                        self.logger.log(f'{self.__class__.__name__}:epoch={epoch}, act_drl={degact}, reward={reward}, regret=None')
                    self.his_reward.append(reward)
                    self.his_state.append(current_state_ndarry)

                    epoch += 1

                if epoch == self.total_epoches:
                    break

                episode_steps += 1
                if episode_steps == MAX_EP_STEP:
                    mask = 1
                    done =True
                else:
                    mask = float(not done)
                
                try:
                    ###n-step return###
                    acm_reward = 0
                    for j in range(self.dbag_args.nstep):
                        acm_reward += np.power(self.dbag_args.gamma, j) * self.his_reward[epoch - self.dbag_args.nstep + j]

                    self.agent.append_sample(self.his_state[epoch - self.dbag_args.nstep], self.his_degact[epoch - self.dbag_args.nstep], acm_reward, next_state, mask)
                except:
                    pass

        self.result_saver()
        self.logger.log(f'------------------{datetime.now()} {self.__class__.__name__} finished---------------------\n')

    # auxiliar functions
    def result_saver(self):
        
        suffix = self.configs["opt"]["model"]["which_model"]["name"][1]
        
        save_dicts = {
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
            'user_channel_index': self.bo_network.objective.user_channel_index_recoder,
        }

        for key, data in save_dicts.items():
            filename = self.configs['results']['name'][key]
            self.data_manager.data_saver(mydata=data, filename=filename, suffix=suffix, is_result=True)
