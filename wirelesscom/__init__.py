from utils.utils import init_obj


def define_modulator(logger, modu_opt):
    ret = init_obj(opt=modu_opt, logger=logger, default_file_name='wirelesscom.modulation', init_type='Modulator')

    return ret


def define_quantizer(logger, quant_opt):
    ret = init_obj(opt=quant_opt, logger=logger, default_file_name='wirelesscom.quantization', init_type='Quantizer')

    return ret


def create_wirelesscom(**cfg_network):
    opt = cfg_network['opt']
    logger = cfg_network['logger']

    channel_opt = opt['model']['wireless_com']
    channel_opt['args'].update(cfg_network)

    ret = init_obj(opt=channel_opt, logger=logger, default_file_name='wirelesscom.comm_modules',
                   init_type='WirelessComm')

    return ret
