import torch
import time
import numpy as np
import inspect
import gc

from botorch.acquisition import analytic
from botorch import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood

from networks.my_kernels import MixedSingleTaskGPWithTemporal
from utils.utils import EWMAStandardizer


class BoModule(object):
    def __init__(self, **configs):
        self.objective = configs['obj']
        self.data_manager = configs['data_manager']
        self.logger = configs['logger']
        self.bo_filename = configs['bo_filename']
        self.device = configs['opt']['gpu_ids']
        self.num_user = configs['opt']['model']['objective']['args']['num_user']
        self.clip = configs['clip_num']
        
        self.method = configs['opt']['model']['which_model']['name'][1]
        
        method_settings = {
            "BOReL": {
                "content_level": 0,
                "temporal_dim": []
            },
            "BOReLTime": {
                "content_level": 1,
                "temporal_dim": [2 * self.num_user]
            },
            "BOReLTimeX": {
                "content_level": 2,
                "temporal_dim": [2 * self.num_user]
            }
        }
        default_method_info = {
            "content_level": 1,
            "temporal_dim": []
        }
        method_info = method_settings.get(self.method, default_method_info)
        self.content_level = method_info["content_level"]
        self.temporal_dim = method_info["temporal_dim"]
        
        total_epoches = configs['opt']['model']['which_model']['args']['train']['n_epoch']
        self.normalizer = EWMAStandardizer(device=self.device)
        self.normalizer.fit_minmax('degact_inputs', float(self.objective.num_decision))
        self.normalizer.fit_minmax('epoch_ids', float(total_epoches))
        self.normalizer.fit_minmax('channel_state', float(2))
        self.normalizer.fit_minmax('inference_inputs', float(5))
        self.normalizer.fit_minmax('delay_inputs', float(5))

        suggested_init_degact = self.objective.init_degact     
        act_shape = suggested_init_degact.shape[-1]
        num_obs_init = configs['opt']['model']['actor_network']['args']['his_length']
        self.his_degact_inputs = torch.empty(total_epoches+num_obs_init, act_shape, device=self.device)
        self.his_eval_outputs = torch.empty(total_epoches+num_obs_init, 1, device=self.device)

        self.his_degact_inputs[:num_obs_init] = suggested_init_degact
        self.his_eval_outputs[:num_obs_init] = self.objective.init_reward
        self.num_obs = num_obs_init
        
        # specify the dimensions of discrete degradation action input
        # format: [t, c1, c2,... c_numuser, d1, d2, ..., d_numuser]
        self.degact_dims = list(range(self.num_user, 2 * self.num_user))
                
        self.use_rbf_in_cont_kernel = configs["use_rbf_in_cont_kernel"]
        self.use_dis_kernel = configs["use_dis_kernel"]
        self.gp_model = None
        self.model_update_interval = configs['model_update_interval']
        self.std_update_interval = configs['std_update_interval']
        
        try:
            self.AcquisitionFunc = getattr(analytic, configs['acquisition_func'])
        except AttributeError:
            self.logger.log('function {} not found. please use the following available '
                            'acquisition functions {}').format(configs['acquisition_func'], dir(analytic))
            
        degact_size = suggested_init_degact.size(0)  
        self.time_list = [time.time()] * degact_size
        self.elapse_list = [0.0] * degact_size
        self.pred_mean_list = [0.0] * degact_size
        self.pred_std_list = [0.0] * degact_size
        self.pred_var_list = [0.0] * degact_size

        self.logger.log('BO Initialization.')

    def action_suggest(self, candi_actions: torch.Tensor, epoch: int = 0):
        start_time = time.time()
        is_candi_actions_tensor = isinstance(candi_actions, torch.Tensor)
        candi_actions_in_array = candi_actions.detach().cpu().numpy() if is_candi_actions_tensor else candi_actions
        acquisition_values = self.acq_evaluate(candi_actions=candi_actions_in_array, epoch=epoch)
        nonnan_ind = ~torch.isnan(acquisition_values)
        
        if not nonnan_ind.all():
            candi_actions = candi_actions[nonnan_ind]
            acquisition_values = acquisition_values[nonnan_ind]

        suggestion_id = acquisition_values.argmax().item()
        max_acq_values = acquisition_values.max().item()
        suggest_degact = candi_actions[suggestion_id] 
        suggest_degact = suggest_degact if is_candi_actions_tensor else torch.tensor(suggest_degact, device=self.device)

        end_time = time.time()
        processing_time = end_time - start_time

        self.elapse_list.append(processing_time)

        return suggest_degact, suggestion_id, max_acq_values

    def action_evaluate(self, action: torch.Tensor, env_state_update: bool=True):
        # the output reward is a tensor
        # the env state is updated in obj.evaluate in default
        reward = self.objective.evaluate(degact=action, env_state_update=env_state_update)
        action = torch.tensor(action, device=self.device) if not isinstance(action, torch.Tensor) else action
        if reward is not None and env_state_update:
            # update history inputs and data recorder in bo_data
            # self.degact_inputs = torch.cat([self.degact_inputs, action.view(1, -1)], 0)
            # self.eval_outputs = torch.cat([self.eval_outputs, reward.view(1, 1)])

            self.his_degact_inputs[self.num_obs] = action
            self.his_eval_outputs[self.num_obs] = reward
            self.num_obs += 1

            self.time_list.append(time.time())

        return reward

    def acq_evaluate(self, candi_actions: np.ndarray, epoch: int, gp_update: bool=True):
        # update gp_model
        self.surrogate_model(epoch=epoch, gp_update=gp_update)
        params = self.acq_param_callback()
        acq = self.AcquisitionFunc(**params)

        candi_actions = candi_actions.reshape(-1, 1, self.num_user)
        candi_num = candi_actions.shape[0]

        current_channel_state = self.objective.observed_state[:self.objective.total_state_length - 1:self.objective.state_length_each_user, -1]
        current_channel_states_for_candis = np.tile(current_channel_state[np.newaxis, np.newaxis, :], (candi_num, 1, 1))

        inference_inputs = self.objective.observed_state[3:self.objective.total_state_length - 1:self.objective.state_length_each_user, -1]
        inference_inputs_for_candis = np.tile(inference_inputs[np.newaxis, np.newaxis, :], (candi_num, 1, 1))

        delay_inputs = self.objective.observed_state[4:self.objective.total_state_length - 1:self.objective.state_length_each_user, -1]
        delay_inputs_for_candis = np.tile(delay_inputs[np.newaxis, np.newaxis, :], (candi_num, 1, 1))

        epoch_id = np.array([[[epoch]]], dtype=np.float64)
        epoch_ids = np.tile(epoch_id, (candi_num, 1, 1))
        
        '''
        Why does standardization perform better on "channel_state", "inference_inputs", and "delay_inputs"?

        Fits Gaussian distribution assumptions
        BoTorch and many Bayesian optimization methods are based on Gaussian Processes (GP).
        GP assumes that input features follow some form of stationary distribution. After standardization, the inputs have zero mean and unit variance, which better aligns with the assumptions of Gaussian Processes.
        This allows kernel functions (such as the RBF kernel) to more accurately measure distances and similarities, improving the model’s fitting performance.

        Reduces the impact of outliers
        Min-Max normalization is highly sensitive to extreme values. Outliers can stretch the scaling range, causing most data points to be compressed into a small interval, which leads to loss of information.
        Standardization, by scaling based on mean and standard deviation, is less affected by outliers and results in a more balanced data distribution.

        Improves numerical stability
        Standardized data has zero mean, which prevents large shifts in feature values and enhances numerical stability.
        This benefits gradient computations and kernel evaluations during the optimization process, leading to more stable and efficient training.
        '''
        scaled_channel_states_for_candis = self.normalizer.transform_minmax('channel_state', current_channel_states_for_candis)
        scaled_inference_for_candis = self.normalizer.transform_minmax('inference_inputs', inference_inputs_for_candis)
        scaled_delay_for_candis = self.normalizer.transform_minmax('delay_inputs', delay_inputs_for_candis)
        scaled_candi_actions = self.normalizer.transform_minmax('degact_inputs', candi_actions)
        scaled_epoch_ids = self.normalizer.transform_minmax('epoch_ids', epoch_ids)

        if self.content_level == 0:
            eval_inputs_np = np.concatenate((scaled_channel_states_for_candis, scaled_candi_actions), axis=2)
        elif self.content_level == 1:
            eval_inputs_np = np.concatenate((scaled_channel_states_for_candis, scaled_candi_actions, scaled_epoch_ids), axis=2)
        elif self.content_level == 2:
            eval_inputs_np = np.concatenate((scaled_channel_states_for_candis, scaled_candi_actions, scaled_epoch_ids,
                                            scaled_inference_for_candis, scaled_delay_for_candis), axis=2)
        else:
            raise ValueError(f"Unsupported content_level: {self.content_level}")

        eval_inputs = torch.from_numpy(eval_inputs_np).double()
        acquisition_values = acq(eval_inputs)

        '''
        We found that the eval_inputs is hooked when perform the acq function, see exact_gp.py:
        line 328: 'full_inputs.append(torch.cat([train_input, input], dim=-2))'.
        This will leads to high RAM ocupation as ExSearchAcq loop proceeds.
        This problem is amplified when number of user > 5.
        To tackle with this problem, we can del and release eval_inputs maunally after each acq evaluation.
        This optional method will lead to addional time elapse during acq evaluation.
        '''
        if self.method == 'ExSearchAcq' and self.num_user > 5:
            del eval_inputs
            gc.collect()

        return acquisition_values
    
    def acq_param_callback(self):
        eval_outputs = self.his_eval_outputs[:self.num_obs]
        best_f = eval_outputs.min()
        param_pool = {
            'model': self.gp_model,
            'best_f': best_f,
            'maximize': False,
            'beta': 0.2,
            }
        sig = inspect.signature(self.AcquisitionFunc.__init__)
        selected_params = {k: v for k, v in param_pool.items() if k in sig.parameters and v is not None}
        
        return selected_params
    
    def surrogate_model(self, epoch, gp_update: bool=True):   
        # Early exit if not time to update GP model
        if not (gp_update and epoch % self.model_update_interval == 0):
            return

        channel_state = torch.tensor(self.objective.his_state_recorder[:self.objective.total_state_length - 1:self.objective.state_length_each_user, :].T, device=self.device)
        inference_inputs = torch.tensor(self.objective.his_state_recorder[3:self.objective.total_state_length - 1:self.objective.state_length_each_user, :].T, device=self.device)
        delay_inputs = torch.tensor(self.objective.his_state_recorder[4:self.objective.total_state_length - 1:self.objective.state_length_each_user, :].T, device=self.device)

        # # Fit or update EWMA stats based on epoch control. This is standard Normalize with EWMA
        # self.normalizer.fit_or_update('channel_state', channel_state, epoch=epoch, update_interval=self.std_update_interval)
        # self.normalizer.fit_or_update('inference_inputs', inference_inputs, epoch=epoch, update_interval=self.std_update_interval)
        # self.normalizer.fit_or_update('delay_inputs', delay_inputs, epoch=epoch, update_interval=self.std_update_interval)
        
        # # Fit or update EWMA stats based on epoch control. This is min-max Normalize
        scaled_channel_state = self.normalizer.transform_minmax('channel_state', channel_state)
        scaled_inference_inputs = self.normalizer.transform_minmax('inference_inputs', inference_inputs)
        scaled_delay_inputs = self.normalizer.transform_minmax('delay_inputs', delay_inputs)

        eval_outputs = self.his_eval_outputs[:self.num_obs]
        degact_inputs = self.his_degact_inputs[:self.num_obs, :]

        scaled_degact = self.normalizer.transform_minmax('degact_inputs', degact_inputs)

        if self.clip:
            length = min(self.clip, self.num_obs)

            channel_inputs = scaled_channel_state[-length-1:-1, :]
            degact_inputs = scaled_degact[-length:, :]
            eval_outputs = eval_outputs[-length:, :].to(torch.float64)
            start_idx = self.num_obs - length
            ids = torch.arange(start_idx, start_idx + length, device=self.device).unsqueeze(1).to(torch.float64)
            inference_clip = scaled_inference_inputs[-length:, :]
            delay_clip = scaled_delay_inputs[-length:, :]
        else:
            channel_inputs = scaled_channel_state[:-1, :]
            degact_inputs = scaled_degact
            length = degact_inputs.shape[0]
            eval_outputs = eval_outputs.to(torch.float64)
            ids = torch.arange(length, device=self.device).unsqueeze(1).to(torch.float64)
            inference_clip = scaled_inference_inputs[1:, :]
            delay_clip = scaled_delay_inputs[1:, :]

        scaled_epoch_ids = self.normalizer.transform_minmax('epoch_ids', ids)
        
        base_inputs = torch.cat((channel_inputs, degact_inputs), dim=1).to(torch.float64)
        eval_inputs = base_inputs

        if self.content_level >= 1:
            eval_inputs = torch.cat((eval_inputs, scaled_epoch_ids), dim=1)

        if self.content_level == 2:
            eval_inputs = torch.cat((eval_inputs, inference_clip, delay_clip), dim=1)        

        self.gp_model = MixedSingleTaskGPWithTemporal(train_X=eval_inputs.double(), 
                                                      train_Y=eval_outputs.double(), 
                                                      cat_dims=self.degact_dims,
                                                      temporal_dim=self.temporal_dim,
                                                      use_rbf_in_cont_kernel=self.use_rbf_in_cont_kernel,
                                                      )
        self.gp_model = self.gp_model.to(self.device)
        mll = ExactMarginalLogLikelihood(self.gp_model.likelihood, self.gp_model)

        fit_gpytorch_mll(mll)

        '''
        The temporal kernel (1 - rho)^(diff / 2) may slow parameter convergence at small rho values,
        as the shallow gradient profile necessitates smaller step sizes. This effect is exacerbated 
        with increasing user counts, where high-dimensional parameter spaces amplify convergence delays.
        To boost the training speed when temporal kernel exists, we may leverage the following 
        torch based fitting to update the BO parameters.
        '''
        # fit_gpytorch_mll(self.mll, optimizer=fit_gpytorch_mll_torch)
              
    def save_bo_data(self):
        
        self.data_manager.cp_saver(self.gp_model, filename=self.bo_filename, is_result=True)
