from utils.utils import init_obj


def create_obj(**cfg_network):
    """ create_model """
    opt = cfg_network['opt']
    logger = cfg_network['logger']

    obj_opt = opt['model']['objective']
    obj_opt['args'].update(cfg_network)

    obj = init_obj(opt=obj_opt, logger=logger, default_file_name='networks.network', init_type='Network')

    return obj
