from .sub_networks import BasicMLPBlock
from utils.utils import trunc_normal_, weights_init_
import torch.nn as nn
import torch


class ActorMLP(nn.Module):
    def __init__(self, **configs):
        super().__init__()
        hidden_sizes = configs['hidden_dims']
        input_dims_per_user = configs['input_state_dims_drl_per_user']
        num_user = configs['opt']['model']['objective']['args']['num_user']
        his_length = configs['his_length']
        intput_size = (input_dims_per_user * num_user + 1) * his_length
        num_decision = configs['opt']['model']['objective']['args']['num_decision']
        output_size = num_user * num_decision

        self.fc = BasicMLPBlock(input_size=intput_size,
                                hidden_sizes=hidden_sizes,
                                output_size=output_size)
        self.active = nn.Sigmoid()
        self.apply(weights_init_)

    def forward(self, state):
        state = state.reshape(state.size(0), -1).float()
        y = self.active(self.fc(state)).squeeze()

        return y


class ActorTransformer(nn.Module):
    def __init__(self, **configs):
        super().__init__()
        his_length = configs['his_length']
        emb_size = configs['embedding_size']
        num_heads = configs['num_heads']
        dropout_rate = configs['dropout']
        num_layers = configs['num_layers']
        
        # the total dimension of input state: = input_dims_per_user * num_user + 1
        # i.e., [channel state, degact, bandact, cum_confidence, delay] * num_user + reward
        
        input_dims_per_user = configs['input_state_dims_drl_per_user']
        num_user = configs['opt']['model']['objective']['args']['num_user']
        input_dim = input_dims_per_user * num_user + 1

        # the total dimension of output = num_user * num_decision
        num_decision = configs['opt']['model']['objective']['args']['num_decision']
        output_dim = num_user * num_decision
        
        self.transformer_encoder_layer = nn.TransformerEncoderLayer(d_model=emb_size, 
                                                                    nhead=num_heads, 
                                                                    dropout=dropout_rate,
                                                                    dim_feedforward=emb_size*4)
        self.transformer_encoder = nn.TransformerEncoder(self.transformer_encoder_layer,
                                                         num_layers=num_layers)
        self.state_embedding = nn.Linear(input_dim, emb_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_size))
        trunc_normal_(self.cls_token, std=0.02)
        
        self.fc = nn.Linear(emb_size, output_dim)
        self.active = nn.Sigmoid()
        self.apply(weights_init_)
        
        self.pos_enc = torch.nn.Parameter(torch.zeros(his_length+1, emb_size, requires_grad=True))
        trunc_normal_(self.pos_enc, std=.02)
        
    def forward(self, state):
        # state = (B, input_dim, seq_len)
        state = state.transpose(1, 2).float()
        B = state.shape[0]
        
        state_embed = self.state_embedding(state) #(B, seq_len, emb_size)
        
        cls_tokens = self.cls_token.expand(B, -1, -1) # (B, 1, emb_size)
        cls_state_embed = torch.cat([cls_tokens, state_embed], dim=1) # (B, seq_len+1, emb_size)
        
        cls_state_pos_embed = cls_state_embed + self.pos_enc.unsqueeze(0)
        
        x = self.transformer_encoder(cls_state_pos_embed.transpose(0,1)) # (seq_len+1, B, emb_size)
        x = x.transpose(0, 1) # (B, seq_len+1, emb_size)
        
        y = self.active(self.fc(x[:, 0, :]).squeeze())
        
        return y
    