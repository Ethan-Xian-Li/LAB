from .sub_networks import BasicMLPBlock, BasicConv2d
import torch.nn as nn
import torch
import math


class MNISTClassifierMLPSigmoidQuant(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        encoder_intput_size = kwargs['net_struct']['eninput_dims']
        number_of_classes = 10
        CLF_hidden_sizes_mlp = kwargs['net_struct']['decoder_dims']
        FE_hidden_sizes_mlp = kwargs['net_struct']['encoder_dims']
        clf_intput_size_mlp = kwargs['net_struct']['enoutput_dims']

        quantization_level_in_bits = kwargs['opt']['model']['wireless_com']['args']['quanti_bit']
        feature_extractor_output_size = clf_intput_size_mlp
        classifier0_input_size = clf_intput_size_mlp * quantization_level_in_bits

        self.feature_extractor = nn.Sequential(
            nn.Flatten(),
            BasicMLPBlock(input_size=encoder_intput_size,
                          hidden_sizes=FE_hidden_sizes_mlp,
                          output_size=feature_extractor_output_size),
        )

        self.classifier0 = BasicMLPBlock(input_size=classifier0_input_size,
                                         hidden_sizes=CLF_hidden_sizes_mlp,
                                         output_size=number_of_classes)

        self.data_communication = kwargs['wirelcom']

        # self.attention_mask = FeatureMasker(**kwargs)

    def forward(self, x):
        # x = x.flatten(start_dim=1)
        z = self.feature_extractor(x)

        snr = self.data_communication.snr_producer(z)
        # mask_input = torch.cat((z, snr.unsqueeze(1)), dim=1)
        # mask = self.attention_mask(mask_input)

        # z_masked = torch.mul(z, mask)

        # ------quantization and wireless transmission-------#
        # data transmission
        z_tran = self.data_communication(z, snr)
        # ----------------------------------------------------#

        output0 = self.classifier0(z_tran)

        # x1 = torch.cat((x_tran, x_retran), dim=1)
        # output1 = self.classifier1(x1)

        return output0


class FeatureMasker(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        clf_intput_size_mlp = kwargs.get('CLF_intput_size_mlp')
        FMasker_hidden_sizes_mlp = kwargs.get('FMasker_hidden_sizes_mlp')

        self.feature_attention = nn.Sequential(
            nn.Flatten(),
            BasicMLPBlock(input_size=clf_intput_size_mlp + 1,
                          hidden_sizes=FMasker_hidden_sizes_mlp,
                          output_size=clf_intput_size_mlp),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: input, sampled SNR
        attention = self.feature_attention(x)

        if self.training:
            binary_attention = torch.round(attention)
            binary_attention = (binary_attention - attention).detach() + attention
        else:
            binary_attention = torch.round(attention)

        return binary_attention


class _FeatureExtractor(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        C, H, W = kwargs['opt']['datasets']['data_shape']['image']

        FE_intermediate_channels = kwargs['net_struct']['en_cnn_channels']
        FE_hidden_sizes = kwargs['net_struct']['en_mlp_dims']
        FE_output_size = kwargs['net_struct']['enoutput_dims']

        self.encoder = nn.ModuleList()
        prev_channel = C
        for channel in FE_intermediate_channels:
            self.encoder.append(
                BasicConv2d(in_channel=prev_channel, out_channel=channel, kernel_size=3, stride=1, padding=1))
            prev_channel = channel

        output_cnn_size = math.floor((H / 2 ** len(FE_intermediate_channels) + 2 - 3) / 1) + 1
        self.intput_mlp_size = prev_channel * output_cnn_size ** 2

        self.dense_layer = BasicMLPBlock(input_size=self.intput_mlp_size,
                                         hidden_sizes=FE_hidden_sizes,
                                         output_size=FE_output_size)

    def forward(self, x):
        for layer in self.encoder:
            x = layer(x)
        x = x.view(-1, self.intput_mlp_size)
        x = self.dense_layer(x)
        return x


class _Classifier(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        intput_size = kwargs['net_struct']['enoutput_dims']

        quanti_bit = kwargs['opt']['model']['wireless_com']['args']['quanti_bit']

        mlp_hidden_sizes = kwargs['net_struct']['decoder_dims']
        self.dense_layer = BasicMLPBlock(input_size=intput_size * quanti_bit,
                                         hidden_sizes=mlp_hidden_sizes,
                                         output_size=10)

    def forward(self, x):
        x = self.dense_layer(x)
        return x


class MNISTClassifierCNNSigmoidQuant(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.feature_extractor = _FeatureExtractor(**kwargs)
        self.classifier = _Classifier(**kwargs)
        self.data_communication = kwargs['wirelcom']

    def forward(self, x):

        z = self.feature_extractor(x)

        # snr = self.data_communication.snr_producer(z)

        z_tran = self.data_communication(z)
        # ----------------------------------------------------#

        output = self.classifier(z_tran)

        return output
