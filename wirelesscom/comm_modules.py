import numpy as np
import os
import math
import random
import sys


class DeployBase:
    def __init__(self, **kwargs) -> None:
        self.max_num_user = kwargs['max_num_user']
        self.n_epoch = kwargs['opt']['model']['objective']['args']['task']['max_num_data']
        self.deployment_type = kwargs['user_deployment']['type']
        self.static_channel_flag = kwargs['user_deployment']['static_channel_flag']
    
    def generate_dis_data(self):
        """Generate distribution data for deployment. Should be defined in subclass."""
        raise NotImplementedError("Subclasses must implement this method.")
    

class RandomDeploy(DeployBase):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.max_dis = kwargs['user_deployment']['max_dis']
        self.min_dis = kwargs['user_deployment']['min_dis']
        self.mean_dis = kwargs['user_deployment']['mean_dis']
        self.var_dis = kwargs['user_deployment']['var_dis']

    def generate_dis_data(self):
        dis_norm_random = np.random.normal(loc=self.mean_dis, scale=self.var_dis, size=(1, self.max_num_user))
        distances = np.clip(dis_norm_random, self.min_dis, self.max_dis)
        
        return distances
    

class FixDeploy(DeployBase):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.dis_start = kwargs['user_deployment']['dis_start']
        self.dis_gap = kwargs['user_deployment']['dis_gap']

    def generate_dis_data(self):
        distances = np.arange(self.dis_start, self.dis_start*self.max_num_user+1, self.dis_gap).reshape(1, -1)
        
        return distances


class MovingSquare(DeployBase):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.width = kwargs['user_deployment']['width']
        self.height = kwargs['user_deployment']['height']
        self.speed = kwargs['user_deployment']['speed']
        self.moving_time_slot = kwargs['user_deployment']['moving_time_slot']
        self.max_num_user = kwargs['max_num_user']

        self.edge_server_x = self.width / 2
        self.edge_server_y = self.height / 2
        self.cars = np.array([(random.uniform(0, self.width), 0)
                              for _ in range(self.max_num_user)])
        self.directions = ['right'] * self.max_num_user

    def update_cars_positions(self):
        for i, (x, y) in enumerate(self.cars):
            if self.directions[i] == 'right':
                x_next = min(x + self.speed * self.moving_time_slot, self.width)
                y_next = y
                if x_next == self.width:
                    self.directions[i] = 'up'
            elif self.directions[i] == 'up':
                x_next = x
                y_next = min(y + self.speed * self.moving_time_slot, self.height)
                if y_next == self.height:
                    self.directions[i] = 'left'
            elif self.directions[i] == 'left':
                x_next = max(x - self.speed * self.moving_time_slot, 0)
                y_next = y
                if x_next == 0:
                    self.directions[i] = 'down'
            else:  # direction == 'down'
                x_next = x
                y_next = max(y - self.speed * self.moving_time_slot, 0)
                if y_next == 0:
                    self.directions[i] = 'right'

            self.cars[i] = (x_next, y_next)

    def calculate_distances_to_station(self):
        distances_to_station = []
        for x, y in self.cars:
            distance_to_station = math.sqrt((x - self.edge_server_x) ** 2 + (y - self.edge_server_y) ** 2)
            distances_to_station.append(distance_to_station)
        return np.array(distances_to_station)

    def generate_dis_data(self, n_epoch=None):
        n_epoch = self.n_epoch if n_epoch is None else n_epoch
        distances_in_trajectory = []
        for _ in range(n_epoch):
            distances_to_station = self.calculate_distances_to_station()
            distances_in_trajectory.append(distances_to_station)

            self.update_cars_positions()

        distances = np.array(distances_in_trajectory)
        return distances

      
class WirelessComm(DeployBase):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.channel_mode = kwargs['channel']
        self.de = kwargs['pathloss_exp']
        self.ga = kwargs['ga']
        self.bw = kwargs['w']
        self.n0 = 1e-3* np.power(10, 0.1 * kwargs['n0'])
        self.fc = kwargs['fc']
        self.p = kwargs['pt']
        self.seed = kwargs['opt']['seed']
        
        self.data_manager = kwargs['data_manager']
        self.logger = kwargs['logger']
        self.channel_data = []

        self.user_deployment = getattr(sys.modules[__name__], self.deployment_type)(**kwargs)

        self.create_channel()

    def create_channel(self, filename=None):
        if filename is None:
            filename = 'data_{}_{}_channel_max_num_user{}_de{}_seed{}'.format(
                self.deployment_type, self.channel_mode, self.max_num_user, self.de, self.seed)
        
            if self.static_channel_flag:
                if isinstance(self.user_deployment, MovingSquare):
                    raise ValueError(f"user_deployment type cannot be 'MovingSquare' to generate static channel.")
                else:
                    filename += "_static_channel"
                    self.logger.log("CAUTION: We are using static channel in {} type !!!".format(self.deployment_type))
                    self.logger.log("If you want to run in NORMAL mode, please set 'static_channel_flag' to false.")
            filename += ".pickle"
        file_path = os.path.join(self.data_manager.public_data_path, filename)
        if os.access(file_path, os.F_OK):
            self.channel_data = self.data_manager.data_loader(file_path)
        else:
            # produce channel with random deployment
            if self.channel_mode == 'rayleigh':
                self.channel_data = self.rayleigh_channel()
            elif self.channel_mode == 'rician':
                raise ValueError("please define rician channel in comm_modules.py first.")
            else:
                raise ValueError("Invalid channel mode. Please use 'rayleigh' or 'rician' (to be added).")
            logtext = 'Create channel data and save at {}'.format(file_path)
            self.data_manager.data_saver(mydata=self.channel_data, filename=filename, logtext=logtext)
    
    def rayleigh_channel(self):
        if self.static_channel_flag and not isinstance(self.user_deployment, MovingSquare):
            base_alphah = np.random.exponential(1, (1, self.max_num_user))
            alphah = np.repeat(base_alphah, self.n_epoch, axis=0)
        else:
            alphah = np.random.exponential(1, (self.n_epoch, self.max_num_user))

        dis_random = self.user_deployment.generate_dis_data(n_epoch=self.n_epoch)

        de_h = np.ones(self.max_num_user) * self.de
        channel_data = alphah * self.ga * (3* 10**8 / (4 * math.pi * self.fc * dis_random))**de_h
        
        return channel_data

    def compute_rate(self, bandact, channel):
        # expand dim 1 of bandact to compute communication rate
        bandact = np.expand_dims(bandact, axis=1)
        rate = bandact * self.bw * np.log2(1 + self.p * channel / (self.n0 * bandact * self.bw))
        rate = np.nan_to_num(rate)
        if np.min(rate) < 1e-4:
            self.logger.log('Warning! Current rate is too small:')
            self.logger.log('rate is {}. bandact is {}. channel is {}'.format(rate, bandact, channel))
        return rate

    
    