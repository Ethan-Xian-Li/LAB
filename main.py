from utils.logger import Logger
from utils.datamanager import DataManager
from networks import create_actor_network, create_bo_network
from models import create_model
from configs.config import para_init
from wirelesscom import create_wirelesscom
from objs import create_obj


if __name__ == '__main__':
    configs = para_init(config_file='UCB_CAT_RBF_wdelay1_clip256.json')
    logger = Logger(configs=configs)
    data_manager = DataManager(configs=configs, logger=logger)

    wirelcom = create_wirelesscom(
        opt=configs,
        data_manager=data_manager,
        logger=logger,
    )

    objective = create_obj(
        opt=configs,
        data_manager=data_manager,
        logger=logger,
        wirelcom=wirelcom,
    )

    bo_network = create_bo_network(
        opt=configs,
        data_manager=data_manager,
        logger=logger,
        wirelcom=wirelcom,
        obj=objective,
    )

    actor_network = create_actor_network(
        opt=configs,
        logger=logger,
    )

    model = create_model(
        opt=configs,
        logger=logger,
        data_manager=data_manager,
        actor_network=actor_network,
        bo_network=bo_network,
        wirelcom=wirelcom,
    )

    model.run()

