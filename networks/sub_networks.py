import torch.nn as nn


class BasicConv2d(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride=(1, 1),
                 padding=(0, 0), dilation=(1, 1), activation='SELU'):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_channel, out_channel, kernel_size=kernel_size, stride=stride, padding=padding,
                              dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_channel)
        self.activation = getattr(nn, activation)()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.conv(x)
        x = self.activation(x)
        x = self.bn(x)
        x = self.pool(x)
        x = self.dropout(x)

        return x


class BasicMLPBlock(nn.Module):
    def __init__(self, input_size: int, hidden_sizes: tuple, output_size: int, activation='SELU'):
        super(BasicMLPBlock, self).__init__()
        self.hidden_layers = nn.ModuleList()
        self.activation = getattr(nn, activation)()

        if len(hidden_sizes) >= 1:
            for i in range(len(hidden_sizes)):
                self.hidden_layers.append(nn.Linear(input_size, hidden_sizes[i]))
                self.hidden_layers.append(self.activation)
                self.hidden_layers.append(nn.LayerNorm(hidden_sizes[i]))
                input_size = hidden_sizes[i]

        # connect the last hidden layer with output
            self.output_layer = nn.Linear(hidden_sizes[-1], output_size)
        else:
            self.output_layer = nn.Linear(input_size, output_size)

    def forward(self, x):
        for i, layer in enumerate(self.hidden_layers):
            x = layer(x)
        y = self.output_layer(x)

        return y
