from datetime import datetime
from utils import utils
import os


SUFFIX_METHODS = {"BOReL", "BOReLTime", "BOReLTimeX", "ExSearchAcq"}


class Logger:
    def __init__(self, configs):
        self.calendar = datetime.now()
        year, month, day = self.calendar.year, self.calendar.month, self.calendar.day
        self.filename = '/log_{}_{}_{}.txt'.format(year, month, day)
        
        suffix_json_name = os.path.splitext(configs["config_file"])[0]
        suffix_random_seeds = "random_seed_{}".format(configs["seed"])
        suffix_evn_settings = "numuser_{}_deploytype_{}_de_{}".format(configs["model"]["objective"]["args"]["num_user"],
                                                                      configs["model"]["wireless_com"]["args"]["user_deployment"]["type"],
                                                                      configs["model"]["wireless_com"]["args"]["pathloss_exp"])
        test_flage = configs["smoketest"]
        if test_flage:
            suffix_random_seeds += "_test"
            
        suffix_method = configs["model"]["which_model"]["name"][1]
        
        path_parts = [
            configs["base_dir"],
            configs["path"]["results"],
            configs["path"]["logger"],
            suffix_evn_settings,
            suffix_random_seeds,
            suffix_method
        ]
        
        if suffix_method in SUFFIX_METHODS:
            path_parts.append(suffix_json_name)
        
        self.path = os.path.join(*path_parts)
        
        self.log_level_threshold = "INFO"
        utils.mkdirs(self.path, description="logfile")
        # print("Create a log file in path: {}".format(self.path))
        with open(self.path + self.filename, 'a') as file:
            file.write('\n------------------start time: {}---------------------\n'.format(self.calendar))
            file.write('Using config file {}\n'.format(configs['config_file']))

    def log(self, data, log_level="INFO"):
        log_levels = ["DEBUG", "INFO", "WARNING", "ERROR"]

        if log_level not in log_levels:
            raise ValueError("Invalid log level")

        if log_levels.index(log_level) >= log_levels.index(self.log_level_threshold):
            formatted_data = f'{data:<100}'  # 使用左对齐，总宽度为100个字符
            try:
                with open(self.path + self.filename, 'a') as file:
                    file.write(f'[{log_level}] {formatted_data}\n')
                print(f'[{log_level}] {formatted_data}\n')

            except Exception as error:
                print(f"Logging Error: {str(error)}")


# if __name__ == '__main__':
#     from configs.config import para_init
#
#     configs = para_init()
#     logger = Logger(configs)
#     logger.log('这是一条日志信息')
#     logger.log('另一条日志信息')
