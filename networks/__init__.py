from utils.utils import init_obj


def define_network(logger, network_opt):
    """ define network with weights initialization """
    net = init_obj(opt=network_opt, logger=logger, default_file_name='networks.network', init_type='Network')

    # if opt['phase'] == 'train':
    #     logger.log('Network [{}] weights initialize using [{:s}] method.'
    #                .format(net.__class__.__name__, network_opt['args'].get('init_type', 'default')))
        # net.init_weights()
    return net


def create_dif_network(**cfg_network):
    """ create_model """
    opt = cfg_network['opt']
    logger = cfg_network['logger']

    network_opt = opt['model']['dif_network']
    network_opt['args'].update(cfg_network)

    net = init_obj(opt=network_opt, logger=logger, default_file_name='networks.network', init_type='Network')

    return net


def create_clf_network(**cfg_network):
    """ create_model """
    opt = cfg_network['opt']
    logger = cfg_network['logger']

    network_opt = opt['model']['clf_network']
    network_opt['args'].update(cfg_network)

    net = init_obj(opt=network_opt, logger=logger, default_file_name='networks.network', init_type='Network')

    return net


def create_actor_network(**cfg_network):
    """ create_model """
    opt = cfg_network['opt']
    logger = cfg_network['logger']

    network_opt = opt['model']['actor_network']
    network_opt['args'].update(cfg_network)

    net = init_obj(opt=network_opt, logger=logger, default_file_name='networks.network', init_type='Network')

    return net


def create_bo_network(**cfg_network):
    """ create_model """
    opt = cfg_network['opt']
    logger = cfg_network['logger']

    network_opt = opt['model']['bo_network']
    network_opt['args'].update(cfg_network)

    net = init_obj(opt=network_opt, logger=logger, default_file_name='networks.network', init_type='Network')

    return net
