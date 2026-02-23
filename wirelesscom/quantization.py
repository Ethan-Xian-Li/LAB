import torch
import torch.nn as nn
from spikingjelly.activation_based import surrogate, neuron, layer, functional
from utils.utils import int_2_binary


class SNNQuant(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        functional.set_step_mode(self, step_mode='s')
        clf_intput_size_mlp = kwargs['net_struct']['deinput_dims']
        quantization_level_in_bits = kwargs['wirel_com']['quanti_bit']

        self.quantizer = nn.Sequential(
            layer.Linear(clf_intput_size_mlp,
                         clf_intput_size_mlp * quantization_level_in_bits),
            neuron.LIFNode(surrogate_function=surrogate.ATan()),
        )

    def forward(self, x):
        z = self.quantizer(x)

        return z.float()


class SinRoundQuant(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.quantization_level_in_bits = kwargs['wirel_com']['quanti_bit']
        # we use nn.Tanh() before quantization
        self.tanh = nn.Tanh()
        # so the lower and upper bound of x are -1 and 1, respectively
        self.x_min = -1
        self.x_max = 1

    def sin_round(self, x, max_iterations=3, current_iteration=1):
        pi = 3.141592653589793
        result = x - torch.sin(2 * pi * x) / (2 * pi)
        if current_iteration < max_iterations:
            return self.sin_round(result, max_iterations, current_iteration + 1)
        else:
            return result

    def adc(self, x, key_sinround=True):
        # analog / digital converter
        # input x: float tensor
        # output x_quantized: integer tensor
        num_of_bits = self.quantization_level_in_bits
        if self.training and key_sinround:
            x_quantized = self.sin_round((x - self.x_min) / (self.x_max - self.x_min) * (2 ** num_of_bits - 1),
                                         max_iterations=3)
        else:
            x_quantized = torch.round((x - self.x_min) / (self.x_max - self.x_min) * (2 ** num_of_bits - 1))
        return x_quantized

    def dac(self, x):
        # Digital to analog converter
        # input x:
        num_of_bits = self.quantization_level_in_bits
        x_analog = (self.x_max - self.x_min) / (2 ** num_of_bits - 1) * x + self.x_min
        return x_analog.to(x.device)

    # Encoding and Decoding, only for inference
    def encoding(self, x_quantized):
        # input x_quantized: integer tensor
        # output x_binary_encoded: binary tensor
        # we use NBC encoder here
        # x_encoded_binary is in the form of tensor[[[[[0,0,0,1,1,1,0,0],...]], shape is (batch_size,256,2,2,bits)
        x_encoded_binary = int_2_binary(x=x_quantized, bits=self.quantization_level_in_bits)

        return x_encoded_binary.to(self.device)

    @staticmethod
    def decoding(x_demodulated):
        binary_signal_flattened = x_demodulated.view(-1, x_demodulated.size(-1))
        # create decoded_signal with shape of B*C*H*W, 1
        decoded_signal = torch.zeros_like(binary_signal_flattened[:, 0])

        for i in range(binary_signal_flattened.size(-1)):
            decoded_signal += binary_signal_flattened[:, i] * (2 ** (binary_signal_flattened.size(-1) - i - 1))

        # reshape decoded_signal to B C H W
        decoded_signal = decoded_signal.view(x_demodulated.size()[:-1])

        return decoded_signal.float().to(x_demodulated.device)

    def forward(self, x):
        x = self.tanh(x)
        x_quant = self.adc(x)

        if self.training:
            return x_quant
        else:
            return self.encoding(x_quant)


class SigmoidQuant(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        quantization_level_in_bits = kwargs['quanti_bit']
        net_struct = kwargs['opt']['model']['clf_network']['args']['net_struct']
        feature_extractor_output_size = net_struct.get('enoutput_dims', 16)
        # self.quantizer = nn.Sigmoid()

        self.quantblock = nn.Sequential(
            nn.Linear(feature_extractor_output_size,
                      feature_extractor_output_size * quantization_level_in_bits),
        )
        self.quantization = nn.Sigmoid()

    def forward(self, x):
        if self.training:
            x = self.quantblock(x)
            y = self.quantization(x)
        else:
            x = self.quantblock(x)
            values = torch.tensor([0.0], device=x.device)
            y = torch.heaviside(input=x, values=values)
        return y
