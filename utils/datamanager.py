import os
import pickle

import torch
from scipy import io

from utils.utils import mkdirs


class DataManager:
    """
    data manange is used to save/load checkpoints and data.
    public path contains the shared files required to implement the code
    private path contains the implementation results wrt. different configs.json files
    """

    def __init__(self, configs, logger):
        self.configs = configs
        self.logger = logger
        
        model_cfg = configs["model"]
        objective_args = model_cfg["objective"]["args"]
        wireless_args = model_cfg["wireless_com"]["args"]
        path_cfg = configs["path"]

        suffix_random_seeds = "random_seed_{}".format(configs["seed"])
        suffix_wdelay = "wdelay_{}".format(objective_args["weight_factors"]["delay"])
        suffix_evn_settings = "numuser_{}_deploytype_{}_de_{}".format(
            objective_args["num_user"],
            wireless_args["user_deployment"]["type"],
            wireless_args["pathloss_exp"]
        )
        def join_path(*args):
            return os.path.join(*args)
        
        suffix_method_name = model_cfg["which_model"]["name"][1]
        suffix_json_name = os.path.splitext(configs["config_file"])[0]
        suffix_cp = join_path(suffix_method_name, suffix_json_name)

        test_flage = configs["smoketest"]
        if test_flage:
            suffix_random_seeds += "_test"
        
        base_cp_path = join_path(
            configs["base_dir"],
            path_cfg["results"],
            "checkpoint",
            suffix_evn_settings,
            suffix_random_seeds,
            suffix_wdelay,
        )
        
        self.public_cp_path = join_path(
            configs["base_dir"],
            "data",
            path_cfg["checkpoint"]["prepared_cp"],
        )
        self.result_cp_path = join_path(base_cp_path, suffix_cp)
        
        self.result_data_path = join_path(
            configs["base_dir"],
            path_cfg["results"],
            path_cfg["data"]["result_data"],
            suffix_evn_settings,
            suffix_random_seeds,
            suffix_wdelay,
        )
        self.public_data_path = join_path(
            configs["base_dir"],
            "data",
            path_cfg["data"]["prepared_data"],
        )
        
        mkdirs(self.public_cp_path, description="document", logger=logger)
        mkdirs(self.result_cp_path, description="document", logger=logger)
        mkdirs(self.public_data_path, description="document", logger=logger)


    # checkpoint loader and saver
    def cp_loader(self, network, filename, cp_path=None, suffix=None, optimizer=None,
                  scheduler=None, load_schedule=False, is_result=False):
        if cp_path is None:
            cp_path = self.result_cp_path if is_result else self.public_cp_path
        
        if suffix is not None:
            cp_path = os.path.join(cp_path, suffix)
            mkdirs(cp_path)
            
        try:
            file_path = os.path.join(cp_path, filename)
            checkpoint = torch.load(file_path, map_location=self.configs["gpu_ids"])
            network.load_state_dict(checkpoint['model_state_dict'])
            if load_schedule:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                return checkpoint['epoch'], checkpoint['min_loss'], filename
            self.logger.log("Load checkpoint from {}".format(file_path))
        except Exception as error:
            raise FileNotFoundError(
                'This is no {} in path {}. Please train or use another checkpoint: {}'.format(
                    filename, cp_path, str(error)))

    def cp_saver(self, network, epoch=0, min_loss=None, optimizer=None, scheduler=None,
                 is_result=False, cp_path=None, suffix=None, filename='cp_atf_sediffdeco.pth'):
        checkpoint = {
            'epoch': epoch + 1,
            'min_loss': min_loss,
            'model_state_dict': network.state_dict(),
        }
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()

        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()

        if cp_path is None:
            cp_path = self.result_cp_path if is_result else self.public_cp_path
        
        if suffix is not None:
            cp_path = os.path.join(cp_path, suffix)
            mkdirs(cp_path)

        filepath = os.path.join(cp_path, filename)
        try:
            torch.save(checkpoint, filepath)
            self.logger.log("The checkpoint is saved at {}".format(filepath))
        except Exception as error:
            self.logger.log('Checkpoint saving failed:{}'.format(str(error)))

    # data (.pth, .npy, list, or a class) saver and (.pth, .npy, .mat, .pickle (e.g., class, list)) loader
    def data_saver(self, mydata, filename, filepath=None, suffix=None, logtext=None, is_result=False):
        if filepath is None:
            filepath = self.result_data_path if is_result else self.public_data_path
        
        if suffix is not None:
            filepath = os.path.join(filepath, suffix)
            mkdirs(filepath)
            
        filepath = os.path.join(filepath, filename)
        
        if isinstance(mydata, torch.Tensor):
            torch.save(mydata, filepath, pickle_protocol=4)
        else:
            with open(filepath, 'wb') as f: 
                pickle.dump(mydata, f, protocol=4)

        if logtext is not None:
            self.logger.log(logtext)
        else:
            self.logger.log('The data is saved as {}'.format(filepath))

    def data_loader(self, filename, filepath=None, suffix=None, logtext=None, is_result=False):
        if filepath is None:
            filepath = self.result_data_path if is_result else self.public_data_path
        
        if suffix is not None:
            filepath = os.path.join(filepath, suffix)
            mkdirs(filepath)
            
        filepath = os.path.join(filepath, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError("{} does not exsit.".format(filepath))
        
        if filename.endswith('.mat'):
            data = io.loadmat(filepath)
        elif filename.endswith('.pt') or filename.endswith('.pth'):
            data = torch.load(filepath)
        else:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
        if logtext is not None:
            self.logger.log(logtext)
        else:
            self.logger.log('Load data from {}'.format(filepath))
        return data
