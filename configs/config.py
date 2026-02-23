import argparse
import random
import numpy as np
import torch
import torch.backends.cudnn
import torch.cuda
from collections import OrderedDict
import json


def para_init(config_file='opt_3407.json'):
    defaults = dict(
        # base_dir="E:/XIANLI/MyPyProjects/DREBOGpytorch/", # for windows desktop
        base_dir="/Users/xian/Documents/MyProjects/DREBOGpytorch/", # for mac
        config_dir='configs/',
        config_file=config_file,
        action='train',
    )

    ''' parser configs '''
    parsers = argparse.ArgumentParser()
    add_dict_to_argparser(parsers, defaults)
    args = parsers.parse_args()
    args = jsonparser(args)

    ''' cuda devices '''
    # import os
    # gpu_str = ','.join(str(x) for x in args['gpu_ids'])
    # os.environ['CUDA_VISIBLE_DEVICES'] = gpu_str
    # print('export CUDA_VISIBLE_DEVICES={}'.format(gpu_str))

    '''set seed'''
    set_seed(seed=args['seed'], cudnn=True)

    return args


def add_dict_to_argparser(parser, default_dict):
    for k, v in default_dict.items():
        v_type = type(v)
        if isinstance(v, tuple):
            v_type = int
            parser.add_argument(f"--{k}", nargs='+', default=v, type=v_type, action=TupleAction)
            continue
        elif v is None:
            v_type = str
        elif isinstance(v, bool):
            v_type = str2bool
        parser.add_argument(f"--{k}", default=v, type=v_type)


# 自定义Action类实现tuple传参
class TupleAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, tuple(values))


def str2bool(v):
    """
    https://stackoverflow.com/questions/15008758/parsing-boolean-values-with-argparse
    """
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("boolean value expected")


def jsonparser(args):
    json_str = ''
    with open(args.base_dir + args.config_dir + '/' + args.config_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.split('//')[0] + '\n'
            json_str += line
    # data = json.loads(json_str)
    # opt = OrderedDict(data)
    opt = json.loads(json_str, object_pairs_hook=OrderedDict)

    ''' replace the config context using args '''
    opt['action'] = args.action
    opt['base_dir'] = args.base_dir
    opt['config_dir'] = args.config_dir
    opt['config_file'] = args.config_file
    # if args.gpu_ids is not None:
    #     opt['gpu_ids'] = [int(gpu_id) for gpu_id in args.gpu_ids.split(',')]
    # if args.batch is not None:
    #     opt['datasets'][opt['phase']]['dataloader']['args']['batch_size'] = args.batch
    #
    # ''' set cuda environment '''
    # if len(opt['gpu_ids']) > 1:
    #     opt['distributed'] = True
    # else:
    #     opt['distributed'] = False
    #
    # ''' update name '''
    # if args.debug:
    #     opt['name'] = 'debug_{}'.format(opt['name'])
    # elif opt['finetune_norm']:
    #     opt['name'] = 'finetune_{}'.format(opt['name'])
    # else:
    #     opt['name'] = '{}_{}'.format(opt['phase'], opt['name'])
    #
    # ''' set log directory '''
    # experiments_root = os.path.join(opt['path']['base_dir'], '{}_{}'.format(opt['name'], get_timestamp()))
    # mkdirs(experiments_root)
    #
    # ''' save json '''
    # write_json(opt, '{}/config.json'.format(experiments_root))
    #
    # ''' change folder relative hierarchy '''
    # opt['path']['experiments_root'] = experiments_root
    # for key, path in opt['path'].items():
    #     if 'resume' not in key and 'base' not in key and 'root' not in key:
    #         opt['path'][key] = os.path.join(experiments_root, path)
    #         mkdirs(opt['path'][key])
    #
    # ''' debug mode '''
    # if 'debug' in opt['name']:
    #     opt['train'].update(opt['debug'])
    #
    # ''' code backup '''
    # for name in os.listdir('.'):
    #     if name in ['config', 'models', 'core', 'slurm', 'data']:
    #         shutil.copytree(name, os.path.join(opt['path']['code'], name),
    #                         ignore=shutil.ignore_patterns("*.pyc", "__pycache__"))
    #     if '.py' in name or '.sh' in name:
    #         shutil.copy(name, opt['path']['code'])
    return dict_to_nonedict(opt)


def dict_to_nonedict(opt):
    """ convert to NoneDict, which return None for missing key. """
    if isinstance(opt, dict):
        new_opt = dict()
        for key, sub_opt in opt.items():
            new_opt[key] = dict_to_nonedict(sub_opt)
        return NoneDict(**new_opt)
    elif isinstance(opt, list):
        return [dict_to_nonedict(sub_opt) for sub_opt in opt]
    else:
        return opt


class NoneDict(dict):
    def __missing__(self, key):
        return None


def set_seed(seed, cudnn=False):
    torch.manual_seed(seed)  # Seed the RNG for all devices (both CPU and CUDA).
    random.seed(seed)  # Set python seed for custom operators.
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)  # If you are using multi-GPU. In case of one GPU, you can use #
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = True  # Causes cuDNN to deterministically select an algorithm,
    # possibly at the cost of reduced performance
    # (the algorithm itself may be nondeterministic).
    torch.backends.cudnn.deterministic = False  # Causes cuDNN to use a deterministic convolution algorithm,
    # but may slow down performance.
    # It will not guarantee that your training process is deterministic
    # if you are using other libraries that may use nondeterministic algorithms

    if cudnn:
        torch.backends.cudnn.enabled = True  # Controls whether cuDNN is enabled or not.
        # If you want to enable cuDNN, set it to True.
