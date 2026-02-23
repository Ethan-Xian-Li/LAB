import torch


class QPSK:
    # please set drop_last = True when loading dataset
    def __init__(self, **kwargs):
        self.constellation = self.generate_constel()

    @staticmethod
    def generate_constel():
        constellation = torch.tensor([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j], dtype=torch.complex64)
        return constellation

    def modulate(self, x):
        batchsize = x.shape[0]
        # # reshape data into groups with 2 elements (each QPSK symbol includes 2 bits)
        flattened_data = x.view(-1, 2)
        # map to constellation
        symbol_indices = flattened_data[:, 0] * 2 + flattened_data[:, 1]
        symbols = self.constellation[symbol_indices.long()]
        # reshape
        symbols = symbols.view(batchsize, -1)
        return symbols.to(x.device)

    def demodulate(self, x):
        batchsize = x.shape[0]
        # compute the distrance from x to constellation
        distances = torch.abs(x.unsqueeze(-1) - self.constellation.unsqueeze(0).to(x.device))
        # find the nearest constellation
        symbol_indices = torch.argmin(distances, dim=-1)
        # map constellation to bit data
        demodulated_data = torch.stack([torch.div(symbol_indices, 2, rounding_mode='floor'), symbol_indices % 2],
                                       dim=-1)
        # rashape
        decoded_data = demodulated_data.view(batchsize, -1)
        return decoded_data.float()


class QAM16:
    def __init__(self, **kwargs):
        self.com_modulation = kwargs.get('com_modulation_infer')
        self.device = kwargs.get('device')
        self.batch_size = kwargs.get('batch_size')
        self.quantization_level_in_bits = kwargs.get('quantization_level_in_bits')
        self.data_shape = kwargs.get('data_shape')
        self.constellation = self.generate_constel()

    def generate_constel(self):
        constellation = torch.tensor([-3 + 3j, -1 + 3j, 1 + 3j, 3 + 3j,
                                      -3 + 1j, -1 + 1j, 1 + 1j, 3 + 1j,
                                      -3 - 1j, -1 - 1j, 1 - 1j, 3 - 1j,
                                      -3 - 3j, -1 - 3j, 1 - 3j, 3 - 3j], dtype=torch.complex64)
        return constellation.to(self.device)

    def modulate(self, x):
        # 将数据展平以便处理
        flattened_data = x.view(-1, 4)  # 按最后一维分组成四位
        # 将每四位数据映射到一个星座点
        symbol_indices = flattened_data[:, 0] * 8 + flattened_data[:, 1] * 4 + flattened_data[:,
                                                                               2] * 2 + flattened_data[:, 3]
        # 映射到星座点
        symbols = self.constellation[symbol_indices.long()]
        # 重塑成与输入形状相同的形状
        output_shape = x.shape[0:-1] + (int(x.shape[-1] / 4),)
        symbols = symbols.view(tuple(output_shape))
        return symbols

    def demodulate(self, x):
        # 计算每个符号与星座点之间的距离
        distances = torch.abs(x.unsqueeze(-1) - self.constellation.unsqueeze(0))
        # 找到最近的星座点索引
        symbol_indices = torch.argmin(distances, dim=-1)
        # 将星座点索引转换为二进制数据
        demodulated_data = torch.stack([torch.div(symbol_indices, 8, rounding_mode='floor') % 2,
                                        torch.div(symbol_indices, 4, rounding_mode='floor') % 2,
                                        torch.div(symbol_indices, 2, rounding_mode='floor') % 2,
                                        symbol_indices % 2], dim=-1)
        # 重塑成与输入形状相同的形状
        output_shape = x.shape[0:-1] + (int(x.shape[-1] * 4),)
        decoded_data = demodulated_data.view(output_shape)
        return decoded_data

    # def demodulate(self, x):
    #     # 计算每个符号与星座点之间的距离
    #     distances = torch.abs(x.unsqueeze(-1) - self.constellation.unsqueeze(0))
    #     # 找到最近的星座点索引
    #     symbol_indices = torch.argmin(distances, dim=-1)
    #
    #     # 将星座点索引转换为二进制数据
    #     num_bits = int(math.log2(self.constellation.shape[0]))  # 计算每个符号的位数
    #     demodulated_data = torch.zeros_like(symbol_indices, dtype=torch.int64)
    #
    #     for i in range(num_bits):
    #         demodulated_data += ((symbol_indices >> (num_bits - i - 1)) & 1) << i
    #
    #     # 重塑成与输入形状相同的形状
    #     output_shape = x.shape[0:-1] + (int(x.shape[-1] * num_bits),)
    #     decoded_data = demodulated_data.view(output_shape)
    #
    #     return decoded_data
