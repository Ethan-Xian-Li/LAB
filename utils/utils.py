import torch
import time
import os
import json
from pathlib import Path
from datetime import datetime
from functools import partial
import importlib
from types import FunctionType
from torch.nn.parallel import DistributedDataParallel as DDP
import math
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn


# import torch.utils.data
def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()

def sigmoid(x):
        return 1 / (1 + math.exp(-x))

def q_function(x):
    cdf_x = 0.5 * (1 + torch.erf(x / (2 ** 0.5)))
    return 1 - cdf_x


def binarystr_to_binarylist(x):
    # intput x: str
    # output y: list
    y = [float(i) for i in x]
    return y


def binarytensor_to_binarystr(tensor):
    # input: binary tensor
    # output: binary string
    # example:
    # input tensor([[1.0, 0.0, 1.0, 1.0, 0.0],[0.0, 1.0, 0.0, 0.0, 1.0]])
    # output ['10110','01001']
    binary_strings = []
    for row in tensor:
        rounded_row = torch.round(row).to(torch.int)
        binary_string = ''.join([str(element.item()) for element in rounded_row])
        binary_strings.append(binary_string)
    return binary_strings


def arq_crc_decision(received, target, configs, threshold=0.0):
    received = received.float()
    target = target.float()
    diff_ratio = torch.mean(torch.abs(received - target), dim=(1, 2))
    # if the difference between received and target is greater than threshold, then retransmit
    ARQ_decision = torch.where(diff_ratio > threshold,
                               torch.tensor(1).to(configs.device),
                               torch.tensor(0).to(configs.device))
    return ARQ_decision


def int_2_binary(x, bits: int):
    # input tensor x is in the shape of B, C, H, W
    # bits is the number of binary bits used to present the integer
    # make sure that x is of int type
    x = x.int()

    binary_repr_list = []
    for value in x.view(-1).tolist():
        binary_repr = format(value, '0' + str(bits) + 'b')
        binary_repr_list.append(binary_repr)

    binary_signal = torch.tensor([list(map(int, binary_repr)) for binary_repr in binary_repr_list], dtype=torch.int)

    new_shape = x.shape + (bits,)

    binary_signal = binary_signal.view(new_shape)
    return binary_signal


def ser_in_average(x, y):
    # x and y are tensors with size torch.size(batchsize, N)
    nonequal_elements = torch.ne(x, y)
    nonequal_counts = torch.sum(nonequal_elements, dim=1)
    ser_avr = torch.mean(nonequal_counts / x.shape[1])
    return ser_avr


def timing_decorator(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        execution_time = end_time - start_time
        print(f"{func.__name__} took {execution_time} seconds")
        return result

    return wrapper


def sin_round(x, max_iterations=3, current_iteration=1):
    pi = 3.141592653589793
    result = x - torch.sin(2 * pi * x) / (2 * pi)
    if current_iteration < max_iterations:
        return sin_round(result, max_iterations, current_iteration + 1)
    else:
        return result


def cat_entropy(x):
    import torch.distributions as dist

    cat = dist.Categorical(probs=x)

    entropy = cat.entropy()

    return entropy.unsqueeze(dim=1)


def plot_scatter(data, label):
    import matplotlib.pyplot as plt

    data = data.cpu().detach().numpy()
    label = label.cpu().detach().numpy()

    plt.scatter(data, label)
    plt.xlabel('Predict')
    plt.ylabel('Label')
    plt.title('Data and Label Relationship')
    plt.show()


class AvgMeter(object):
    def __init__(self, num=40):
        self.num = num
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        self.losses = []

    def update(self, val, n=1):
        self.val = val
        self.sum += val
        self.count += n
        self.avg = self.sum / self.count
        self.losses.append(val)


def init_obj(opt, logger, *args, default_file_name='default file', given_module=None,
             init_type='Network', **modify_kwargs):
    """
    finds a function handle with the name given as 'name' in config,
    and returns the instance initialized with corresponding args.
    """
    if opt is None or len(opt) < 1:
        logger.log('Option is None when initialize {}'.format(init_type))
        return None

    ''' default format is dict with name key '''
    if isinstance(opt, str):
        opt = {'name': opt}
        logger.log('Config is a str, converts to a dict {}'.format(opt))

    name = opt['name']
    ''' name can be list, indicates the file and class name of function '''
    if isinstance(name, list):
        file_name, class_name = name[0], name[1]
    else:
        file_name, class_name = default_file_name, name
    try:
        if given_module is not None:
            module = given_module
        else:
            module = importlib.import_module(file_name)

        attr = getattr(module, class_name)
        kwargs = opt.get('args', {})
        kwargs.update(modify_kwargs)
        ''' import class or function with args '''
        if isinstance(attr, type):
            ret = attr(*args, **kwargs)
            ret.__name__ = ret.__class__.__name__
        elif isinstance(attr, FunctionType):
            ret = partial(attr, *args, **kwargs)
            ret.__name__ = attr.__name__
        else:
            raise NotImplementedError
            # ret = attr
        logger.log('{} [{:s}() form {:s}] is created.'.format(init_type, class_name, file_name))
    except Exception as e:
        raise NotImplementedError('{} [{:s}() form {:s}] not recognized. Error:{}'.format(init_type, class_name,
                                                                                          file_name, str(e)))
    return ret


def mkdirs(paths, description="document", logger=None):
    
    def log(msg):
        if logger is not None:
            logger.log(msg)
        else:
            print(msg)
            
    if isinstance(paths, str):
        if not os.path.exists(paths):
            os.makedirs(paths)
            log(f"Create a {description} in path: {paths}")
        else:
            log(f"{description.capitalize()} already exists at path: {paths}")
    else:
        for path in paths:
            if not os.path.exists(path):
                os.makedirs(path)
                log(f"Create a {description} in path: {path}")
            else:
                log(f"{description.capitalize()} already exists at path: {path}")


def get_timestamp():
    return datetime.now().strftime('%y%m%d_%H%M%S')


def write_json(content, fname):
    fname = Path(fname)
    with fname.open('wt') as handle:
        json.dump(content, handle, indent=4, sort_keys=False)


class NoneDict(dict):
    def __missing__(self, key):
        return None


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


def dict2str(opt, indent_l=1):
    """ dict to string for logger """
    msg = ''
    for k, v in opt.items():
        if isinstance(v, dict):
            msg += ' ' * (indent_l * 2) + k + ':[\n'
            msg += dict2str(v, indent_l + 1)
            msg += ' ' * (indent_l * 2) + ']\n'
        else:
            msg += ' ' * (indent_l * 2) + k + ': ' + str(v) + '\n'
    return msg


def set_gpu(args, distributed=False, rank=0):
    """ set parameter to gpu or ddp """
    if args is None:
        return None
    if distributed and isinstance(args, torch.nn.Module):
        return DDP(args.cuda(), device_ids=[rank], output_device=rank, broadcast_buffers=True,
                   find_unused_parameters=False)
    else:
        return args.cuda()


def set_device(args, distributed=False, rank=0):
    """ set parameter to gpu or cpu """
    if torch.cuda.is_available():
        if isinstance(args, list):
            return (set_gpu(item, distributed, rank) for item in args)
        elif isinstance(args, dict):
            return {key: set_gpu(args[key], distributed, rank) for key in args}
        else:
            args = set_gpu(args, distributed, rank)
    return args


def gather(consts: torch.Tensor, t: torch.Tensor):
    """Gather consts for $t$ and reshape to feature map shape"""
    c = consts.gather(-1, t)
    return c.reshape(-1, 1, 1, 1)


def id_prob_to_action(id_prob: torch.Tensor, epsilon: float):
    # epsilon: exploration probability of new action
    if np.random.uniform() > epsilon:
        mask_id = torch.max(id_prob, 1)[1].data
    else:
        mask_id = np.random.randint(0, id_prob.shape[1])
    # covert mask_id into binary
    split_num = np.log2(id_prob.shape[1])
    binary_action = (mask_id & (1 << torch.arange(split_num-1, -1, -1)).to(mask_id.device)).ne(0).byte()

    return binary_action


def data_split_mask(data: torch.Tensor, configs, action: torch.Tensor = None):
    data_c = data.clone()
    split_num = configs['opt']['datasets']['data_shape']['split_num']
    *_, data_size = configs['opt']['datasets']['data_shape']['latent']
    batch_size = data_c.shape[0]

    data_c = data_c.view(batch_size, split_num, data_size // int(math.sqrt(split_num)),
                         data_size // int(math.sqrt(split_num)))

    if action is None:
        # no mask when num_mask_blocks=0
        num_mask_blocks = torch.randint(0, split_num, (batch_size,))

        for i in range(batch_size):
            mask_ids = torch.randperm(split_num)[:num_mask_blocks[i].item()]
            data_c[i, mask_ids, :, :] = 0
    else:
        # mask action is given
        ids = torch.nonzero(action == 1)
        if ids.numel() > 0:
            for i in range(batch_size):
                mask_ids = ids.squeeze()
                data_c[i, mask_ids, :, :] = 0

    data_c = data_c.view(batch_size, 1, data_size, data_size)

    return data_c.to(data.device), action


class ComplexMatrixConverter:
    # convert a complex matrix of tensor.shape([batchsize, a]) into a real matrix of tensor.shape([batchsize, 2a])
    # example:
    # A = tensor([1+1j,1-1j], [-1+1j,-1-1j])
    # c2r(A) =
    def __init__(self, configs):
        self.batch_size = configs['opt']['datasets']['dataloader']['batch_size']
        self.data_size = configs['opt']['datasets']['data_shape']['latent'][1]

    def c2r(self, x: torch.Tensor):
        real_part = x.real
        imaginary_part = x.imag
        y = torch.stack([real_part.flatten(), imaginary_part.flatten()], dim=1).view(self.batch_size, 1,
                                                                                     self.data_size, -1)
        return y.to(x.device)

    def r2c(self, x: torch.Tensor):
        x = x.view(self.batch_size, -1)
        real_part = x[:, ::2].view(-1, 1)
        imaginary_part = x[:, 1::2].view(-1, 1)
        y = torch.complex(real_part, imaginary_part).view(self.batch_size, -1)
        return y.to(x.device)


def show_img(img):
    plt.imshow(img, cmap='viridis')
    plt.colorbar()
    plt.show()

def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    r"""Fills the input Tensor with values drawn from a truncated
    normal distribution. The values are effectively drawn from the
    normal distribution :math:`\mathcal{N}(\text{mean}, \text{std}^2)`
    with values outside :math:`[a, b]` redrawn until they are within
    the bounds. The method used for generating the random values works
    best when :math:`a \leq \text{mean} \leq b`.
    Args:
        tensor: an n-dimensional `torch.Tensor`
        mean: the mean of the normal distribution
        std: the standard deviation of the normal distribution
        a: the minimum cutoff value
        b: the maximum cutoff value
    Examples:
        >>> w = torch.empty(3, 5)
        >>> nn.init.trunc_normal_(w)
    """
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)

def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    # Cut & paste from PyTorch official master until it's in a few official releases - RW
    # Method based on https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    def norm_cdf(x):
        # Computes standard normal cumulative distribution function
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        print("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
                      "The distribution of values may be incorrect.",)

    with torch.no_grad():
        # Values are generated by using a truncated uniform distribution and
        # then using the inverse CDF for the normal distribution.
        # Get upper and lower cdf values
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)

        # Uniformly fill tensor with values from [l, u], then translate to
        # [2l-1, 2u-1].
        tensor.uniform_(2 * l - 1, 2 * u - 1)

        # Use inverse cdf transform for normal distribution to get truncated
        # standard normal
        tensor.erfinv_()

        # Transform to proper mean, std
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)

        # Clamp to ensure it's in the proper range
        tensor.clamp_(min=a, max=b)
        return tensor
    
def weights_init_(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight, gain=1.0)
        torch.nn.init.constant_(m.bias, 0.0)


class EWMAStandardizer:
    def __init__(self, alpha=0.1, eps=1e-9, device='cpu'):
        """
        EWMA Standardizer supporting multiple named datasets and scalar normalization.
        """
        self.alpha = alpha
        self.eps = eps
        self.device = device
        self.params = {}

    def _to_tensor(self, data):
        if isinstance(data, torch.Tensor):
            return data.to(self.device)
        if isinstance(data, np.ndarray):
            return torch.from_numpy(data).to(self.device)
        if isinstance(data, (float, int)):
            return torch.tensor(data, device=self.device)
        raise TypeError(f"Unsupported data type: {type(data)}")

    def fit(self, name, data):
        data = self._to_tensor(data)
        dim = -2 if data.dim() > 1 else -1
        mean = data.mean(dim=dim, keepdim=True)
        var = data.var(dim=dim, keepdim=True, unbiased=False).clamp(min=self.eps)
        self.params[name] = {'mean': mean, 'var': var, 'std': var.sqrt(), 'dim': dim}

    def update(self, name, data):
        if name not in self.params:
            raise ValueError(f"{name} not initialized. Call fit() first.")
        p = self.params[name]
        data = self._to_tensor(data)
        batch_mean = data.mean(dim=p['dim'], keepdim=True)
        batch_var = data.var(dim=p['dim'], keepdim=True, unbiased=False).clamp(min=self.eps)
        new_mean = self.alpha * batch_mean + (1 - self.alpha) * p['mean']
        mean_diff_sq = (batch_mean - new_mean).pow(2)
        new_var = self.alpha * (batch_var + mean_diff_sq) + (1 - self.alpha) * p['var']
        new_var = new_var.clamp(min=self.eps)
        p.update({'mean': new_mean, 'var': new_var, 'std': new_var.sqrt()})

    def fit_or_update(self, name, data, epoch=None, update_interval=1):
        if name not in self.params:
            self.fit(name, data)
        elif epoch is not None and epoch % update_interval == 0:
            self.update(name, data)

    def transform(self, name, data):
        if name not in self.params:
            raise ValueError(f"{name} not initialized. Call fit() first.")
        p = self.params[name]
        data_tensor = self._to_tensor(data)
        std_safe = p['std'].clone()
        std_safe[std_safe < self.eps] = 1.0  # avoid div zero
        normalized = (data_tensor - p['mean']) / std_safe
        if isinstance(data, np.ndarray):
            return normalized.cpu().numpy()
        if isinstance(data, (float, int)):
            return normalized.item()
        return normalized

    def fit_minmax(self, name, value):
        max_val = self._to_tensor(value)
        self.params[name] = {'min': torch.zeros_like(max_val), 'max': max_val}

    def transform_minmax(self, name, value):
        if name not in self.params:
            raise ValueError(f"Normalizer params for {name} not found.")
        p = self.params[name]
        val_tensor = self._to_tensor(value)
        if torch.any(p['max'] == 0):
            raise ValueError(f"Max value for {name} contains zero(s), cannot normalize.")
        normalized = val_tensor / p['max']
        if isinstance(value, np.ndarray):
            return normalized.cpu().numpy()
        if isinstance(value, (float, int)):
            return normalized.item()
        return normalized


class EWMAMinMaxNormalizer:
    def __init__(self, alpha=0.1, eps=1e-9, device='cpu'):
        """
        alpha: EWMA smoothing factor, range (0,1), larger means more responsive to new data
        eps: small constant to avoid division by zero
        device: torch device
        """
        self.alpha = alpha
        self.eps = eps
        self.device = device
        self.params = {}  # Store min and max for each feature name, format {'min': tensor, 'max': tensor}

    def fit(self, name, data):
        """
        Initialize min and max from data.
        data can be numpy array or torch tensor.
        """
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data).to(self.device)
        dim = -2 if data.dim() > 1 else -1
        min_vals, _ = torch.min(data, dim=dim, keepdim=True)
        max_vals, _ = torch.max(data, dim=dim, keepdim=True)
        self.params[name] = {'min': min_vals, 'max': max_vals}

    def update(self, name, data):
        """
        Update EWMA min and max with new data.
        """
        if name not in self.params:
            self.fit(name, data)
            return
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data).to(self.device)
        dim = -2 if data.dim() > 1 else -1
        batch_min, _ = torch.min(data, dim=dim, keepdim=True)
        batch_max, _ = torch.max(data, dim=dim, keepdim=True)

        current_min = self.params[name]['min']
        current_max = self.params[name]['max']

        # EWMA update formula
        new_min = self.alpha * batch_min + (1 - self.alpha) * current_min
        new_max = self.alpha * batch_max + (1 - self.alpha) * current_max

        self.params[name].update({'min': new_min, 'max': new_max})

    def fit_or_update(self, name, data, epoch=None, update_interval=1):
        """
        Fit if params do not exist; otherwise update based on epoch and update_interval.
        """
        if name not in self.params:
            self.fit(name, data)
        elif epoch is not None and epoch % update_interval == 0:
            self.update(name, data)

    def transform(self, name, data):
        """
        Normalize data to [0,1] using current EWMA min and max.
        """
        if name not in self.params:
            raise ValueError(f"Normalizer params for {name} not found. Please call fit() or update() first.")
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data).to(self.device)
            is_numpy = True
        else:
            is_numpy = False

        p = self.params[name]
        min_vals, max_vals = p['min'], p['max']
        denom = max_vals - min_vals + self.eps
        normalized = (data - min_vals) / denom

        if is_numpy:
            return normalized.cpu().numpy()
        else:
            return normalized

    def fit_transform(self, name, data):
        """
        Convenience method to fit and transform data in one step.
        """
        self.fit(name, data)
        return self.transform(name, data)

