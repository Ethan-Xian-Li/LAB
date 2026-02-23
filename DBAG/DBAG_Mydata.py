import argparse
import numpy as np
import itertools
import torch
import random
import math
from sac_framework import SAC
import torch.nn as nn
import numpy as np
import os
import pickle
from scipy import io

##################################################################################
##################argparse for easy parameter tunning#######################################
##################################################################################
parser = argparse.ArgumentParser(description='PyTorch Soft Actor-Critic Args')
parser.add_argument('--env-name', default="HalfCheetah-v2",
                    help='Mujoco Gym environment (default: HalfCheetah-v2)')
parser.add_argument('--policy', default="Gaussian",
                    help='Policy Type: Gaussian | Deterministic (default: Gaussian)')
parser.add_argument('--eval', type=bool, default=True,
                    help='Evaluates a policy a policy every 10 episode (default: True)')
parser.add_argument('--gamma', type=float, default=0.6, metavar='G',
                    help='discount factor for reward (default: 0.99)')
parser.add_argument('--tau', type=float, default=0.005, metavar='G',
                    help='target smoothing coefficient (default: 0.005)')
parser.add_argument('--alr', type=float, default=0.00025, metavar='G',
                    help='learning rate (default: 0.0003)')
parser.add_argument('--clr', type=float, default=0.0025, metavar='G',
                    help='learning rate (default: 0.005)')
parser.add_argument('--alpha', type=float, default=0.2, metavar='G',
                    help='Temperature parameter determines the relative importance of the entropy\
                            term against the reward (default: 0.2)')
parser.add_argument('--automatic_entropy_tuning', type=bool, default=True, metavar='G',
                    help='Automaically adjust (default: False)')
parser.add_argument('--seed', type=int, default=3409, metavar='N',
                    help='random seed (default: 1)')
parser.add_argument('--batch_size', type=int, default=256, metavar='N',
                    help='batch size (default: 256)')
parser.add_argument('--num_steps', type=int, default=5000, metavar='N',
                    help='maximum number of steps (default: 1000000)')
parser.add_argument('--hidden_size', type=int, default=256, metavar='N',
                    help='hidden size (default: 256)')
parser.add_argument('--updates_per_step', type=int, default=1, metavar='N',
                    help='model updates per simulator step (default: 1)')
parser.add_argument('--start_steps', type=int, default=2000, metavar='N',
                    help='Steps sampling random actions (default: 10000)')
parser.add_argument('--target_update_interval', type=int, default=1, metavar='N',
                    help='Value target update per no. of updates per step (default: 1)')
parser.add_argument('--replay_size', type=int, default=1024, metavar='N',
                    help='size of replay buffer (default: 10000000)')
parser.add_argument('--cuda', type=bool, default=False,
                    help='run on CUDA (default: False)')
parser.add_argument('--device', type=str, default='cpu',
                    help='run on CUDA (default: False)')
parser.add_argument('--history_length', type=int, default=5, metavar='N',
                    help='the state length')
parser.add_argument('--filename', type=str, default='test', help='save_file_name')
parser.add_argument('--num_header', type=int, default=4)
parser.add_argument('--num_layer', type=int, default=1)
parser.add_argument('--dataset', type=str, default='SelfDriving')
parser.add_argument('--user', type=int, default=3)
parser.add_argument('--maxep', type=int, default=300)
parser.add_argument('--eta', type=float, default=1)
parser.add_argument('--embedding_size', type=int, default=128)
parser.add_argument('--drop', type=float, default=0.5)
parser.add_argument('--rat', type=float, default=0.01)
parser.add_argument('--nstep', type=int, default=3)
parser.add_argument('--alpha_lr', type=float, default=0.01)
parser.add_argument('--layers', type=int, default=1)
args = parser.parse_args()

##############################################################################
##################Hyper Parameters############################################
##############################################################################
random.seed(args.seed)
np.random.seed(args.seed)

F_c = 2.4*1e9  # carrier bandwidth
A_d = 4.11  # antenna gain
degree = 2.4  # path loss value
light = 3*1e8  # speed of light
v0=1e-3 * np.power(10, 0.1 * -174)*10**6
eta=args.eta
MAX_EP_STEP = args.maxep
bandw_ttl=5
P=0.1
scale_reward=100
num_of_user=args.user
history_length=args.history_length
gamma=args.gamma
args.gamma=np.power(gamma,args.nstep)


#############################################################################################################################
###Load the channel, object detection result, and resource allocation datasets############################################
##########################################################################################################################
seed = args.seed
base_data_path = r'E:\XIANLI\MyPyProjects\DREBOGpytorch\DBAG-main\mydata\prepared_data'
channel_file = f'data_MovingSquare_rayleigh_channel_max_num_user10_de2.4_seed{seed}.pickle'
channel_filepath = os.path.join(base_data_path, channel_file)

with open(channel_filepath, 'rb') as f:
    channel_hist=pickle.load(f)

channel_state = channel_hist[:, :num_of_user]

if args.dataset=='SelfDriving':
    def user_location_reset():
        usi_file = f'data_screen_start_index_num_user_3_seed{seed}.pickle'
        usi_filepath = os.path.join(base_data_path, usi_file)
        
        with open(usi_filepath, 'rb') as f:
            user_screen_index=pickle.load(f)
            
        user_channel_index = 0
        return user_screen_index, user_channel_index
    
    # def user_location_reset_test():
    #     user_screen_index=np.zeros((num_of_user,))
    #     for i in range(num_of_user):
    #         user_screen_index[i]=np.random.randint(9000,10000)
    #     user_screen_index=user_screen_index.astype('int')
    #     return user_screen_index    

    selfdiving_file = 'SelfDriving_yolo11x.pickle'
    selfdiving_filepath = os.path.join(base_data_path, selfdiving_file)
    with open(selfdiving_filepath,'rb') as f:
        inf_result = pickle.load(f)
        
    i_time = inf_result["inference_time"]
    d_time = inf_result["degradation_time"]
    c_c = inf_result["cum_confidence"] 
    A5 = inf_result["accuracy_0.5"]
    AP7 = inf_result["accuracy_0.75"]
    
    resolution = 1920*1200
    degrade_level = np.array([1.0, 0.5, 0.25, 0.125])
    image_datasize = degrade_level ** 2 * resolution * 8 * 3
else:
    print('There is no dataset named ',args.dataset)
    exit()

length_ratio=7


#####################################################################################################
########Pre-Train the DNN for Bandwidth Allocation###################################################
#####################################################################################################

def weights_init_(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight, gain=1)
        torch.nn.init.constant_(m.bias, 0)


class BandAllocNet(nn.Module):
    def __init__(self):
        super(BandAllocNet, self).__init__()
        self.num_user = num_of_user
        self.fc_layers = nn.ModuleList([
            nn.Linear(2 * self.num_user, 128),
            nn.Linear(128, 16),
            nn.Linear(16, self.num_user)
        ])
        self.active = nn.GELU(approximate='tanh')
        self.softmax = nn.Softmax(dim=1)
        self.apply(weights_init_)

    def forward(self, x):
        for layer in self.fc_layers:
            x = self.active(layer(x))
        x = self.softmax(x)
        return x

bandwidth_allocator = BandAllocNet()
device = torch.device(args.device)

# from sklearn.preprocessing import StandardScaler
# data_normalizer = StandardScaler()

base_cp_path = r'E:\XIANLI\MyPyProjects\DREBOGpytorch\DBAG-main\mydata\prepared_cp'
cvx_cp_filename = 'cp_train_cvx_dataset_MovingSquare_rayleigh_channel_num_user3_de2.4_wd1.pth'
cvx_cp_filepath = os.path.join(base_cp_path, cvx_cp_filename)
checkpoint = torch.load(cvx_cp_filepath, map_location=device)
bandwidth_allocator.load_state_dict(checkpoint['model_state_dict'])

suffix = os.path.splitext(cvx_cp_filename)[0]
nm_filename = 'data_normalizer_' + suffix + '.pickle'
nm_filepath = os.path.join(base_cp_path, nm_filename)

with open(nm_filepath, 'rb') as f:
    data_normalizer = pickle.load(f)

####################################################################################################
##############################Here Comes the main story#############################################
####################################################################################################


def env(a,s,clock):
    ##############Image Offloading################################################
    a=np.floor(a*0.999999)
    channel_c=s[np.arange(0,(num_of_user)*length_ratio,length_ratio),-1]*10**(-7)
    Trans_size=image_datasize[a.astype('int')] 
    if num_of_user==1:
        allocation=np.ones((1,))
    else:
        cvxopt_para=data_normalizer.transform((np.concatenate((channel_c,Trans_size),axis=0)).reshape((1,2*num_of_user)))
        with torch.no_grad():
            allocation=bandwidth_allocator(torch.tensor(cvxopt_para,device=device).float()).cpu().numpy().reshape((num_of_user,))
        if np.sum(allocation)==0:
            allocation[:]=1.0/num_of_user
        else:
            allocation=allocation/np.sum(allocation)

    Uplink_rate=allocation*bandw_ttl*np.log(1+P*channel_c/(v0*allocation*bandw_ttl))/np.log(2)
    Uplink_rate=np.nan_to_num(Uplink_rate)

    if np.min(Uplink_rate)<0.0001:
         print(Uplink_rate)
         print(allocation)
         print(s)
    Trans_time=(Trans_size/(10**6))/(Uplink_rate)
    Trans_time[np.where(Trans_time>1)]=1

    ##############Server Inference################################################
    Inf_time=np.zeros((num_of_user,))
    Inf_cc=np.zeros((num_of_user,1))
    deg_time=np.zeros((num_of_user,))
    acc=0
    for i in range(num_of_user):
        deg_time[i]=d_time[user_screen_index[i],a[i].astype('int')]
        Inf_time[i]=d_time[user_screen_index[i],a[i].astype('int')]
        Inf_cc[i]= c_c[user_screen_index[i],a[i].astype('int')]
        acc+=AP7[user_screen_index[i],a[i].astype('int')]

    ##############Wireless Channel Model##########################################
    

    total_latency=Inf_time+Trans_time+deg_time
    total_latency=total_latency.reshape(num_of_user,1)
    channel_d=channel_hist[:num_of_user,clock]
    new_current_state=np.zeros((num_of_user*length_ratio,1))
    for i in range(num_of_user):
        new_current_state[i*length_ratio,0]=channel_d[i]*10**(7)
        new_current_state[i*length_ratio+1,0]=a[i]
        new_current_state[i*length_ratio+2,0]=Inf_cc[i]
        new_current_state[i*length_ratio+3,0]=deg_time[i]
        new_current_state[i*length_ratio+4,0]=Inf_time[i]
        new_current_state[i*length_ratio+5,0]=Inf_cc[i]
        new_current_state[i*length_ratio+6,0]=allocation[i]
    new_state=np.concatenate((s[:,1:],new_current_state),axis=1)
    
    return scale_reward*(np.mean(Inf_cc)-eta*(np.mean(Inf_time)+np.mean(Trans_time)+np.mean(deg_time))), new_state,Inf_time,Trans_time,Inf_cc,deg_time,acc/num_of_user





#Initialization
action_space=np.ones((num_of_user,))
for i in range(num_of_user):
    action_space[i]=image_datasize.shape[0]
agent = SAC(num_of_user*history_length*length_ratio, action_space, args)


def random_actor(num_of_user):
    action=np.zeros((num_of_user,))
    for j in range(num_of_user):
        action[j]=random.randint(0, image_datasize.shape[0]-1)
    return action

def env_reset(user_screen_index, user_channel_index):
    # Generate the channel gain for next time slot
    s=np.zeros((num_of_user*length_ratio,history_length))
    
    for i in range(num_of_user):
        s[i*length_ratio,-1]= 10**(7)*np.random.exponential() * A_d * (light / (4.0 * 3.141592653589793 * F_c * 1))**degree
    
    obsevered_state_init = np.zeros((num_of_user*length_ratio, history_length))
    user_channel = channel_state[user_channel_index, :] * 1e7
    total_state_length = num_of_user*length_ratio
    obsevered_state_init[:total_state_length-1:length_ratio, -1] = user_channel
    
    for i in range(history_length):
        action=random_actor(num_of_user)
        _,s_,_,_,_,_,_= env(action,s,np.random.randint(19999))
        user_screen_index+=1
        s=s_
    return action,s





# Training Loop
total_numsteps = 0
updates = 0
plot_log=[]
plot_test=[]
step_log=[]
energy_con_log=[]
gain_log=[]
bitrate_request_log=[]
cclog=[]
ttlog=[]
itlog=[]
dtlog=[]
action_log=[]
ap_log=[]
state_log=[]
nstep=args.nstep

for i_episode in itertools.count(1):
    ###Training Initialization
    episode_reward = 0
    episode_reward_with_explore=0
    episode_steps = 0
    last_print_explore=0
    last_print=0
    done = False
    user_screen_index, user_channel_index = user_location_reset()
    store_index=user_screen_index
    action, state=env_reset(user_screen_index, user_channel_index)
    reset_flag=1
    ###############################

    while not done:
        if args.start_steps > total_numsteps:
            #action = env.action_space.sample()  # Sample random action
            if random.random()<1.0/np.sqrt(np.sqrt(total_numsteps+1)):
                action =random_actor(num_of_user)
            else:
                action = agent.select_action(state)
        else:
            action = agent.select_action(state)  # Sample action from policy
            if reset_flag==1:
                agent.alpha_reset(args)
                reset_flag=0
            if total_numsteps==args.num_steps-2000:
                agent.alpha_zeros(args)
        if total_numsteps> args.batch_size:  
            critic_1_loss, critic_2_loss, policy_loss, ent_loss, alpha = agent.update_parameters(args.batch_size, updates,num_of_user,length_ratio,history_length)
            updates += 1

        reward, next_state,itime,ttime,icc,dtime,ap_temp= env(action,state,total_numsteps) # Step
        episode_steps += 1
        total_numsteps += 1
        user_screen_index+=1
        episode_reward += reward
        state_log.append(state)
        step_log.append(reward)
        itlog.append(itime)
        ttlog.append(ttime)
        cclog.append(icc.squeeze())
        action_log.append(action)
        dtlog.append(dtime)
        ap_log.append(ap_temp)
        if episode_steps == MAX_EP_STEP:
            mask = 1
            done =True
        else:
            mask=float(not done)
        episode_reward_with_explore+= reward

        try:
            ###n-step return###
            acm_reward=0
            for jj in range(nstep):
                acm_reward+=np.power(gamma,jj)*step_log[total_numsteps-nstep+jj]

            agent.append_sample(state_log[total_numsteps-nstep], action_log[total_numsteps-nstep], acm_reward, next_state, mask)
        except:
            pass
        state = next_state



        if total_numsteps%99==0:
            print("Episode: {}, total numsteps: {}, episode steps: {}, reward: {}, reward+: {}".format(i_episode, total_numsteps, episode_steps, round((episode_reward-last_print)/99, 2),round((episode_reward_with_explore-last_print_explore)/99, 2)))
            last_print_explore=episode_reward_with_explore
            last_print=episode_reward



    if total_numsteps > args.num_steps:
        break

    plot_log.append(round(episode_reward, 2))
    


file_id=0
file_exists=True
while file_exists:
    if os.path.isfile('./results/'+args.filename+str(file_id)+str(eta)+'.pickle'):
        print('File Exists')
        file_id+=1
    else:
        print('Save_model: ',args.filename+str(file_id))
        agent.save_model(args.filename+str(file_id))
        with open('./results/'+args.filename+str(file_id)+str(eta)+'.pickle', 'wb') as f:
            pickle.dump([ap_log, step_log, itlog,ttlog,cclog,dtlog], f)
        file_exists=False







# total_numsteps = 0
# updates = 0
# plot_log=[]
# plot_test=[]
# step_log=[]
# energy_con_log=[]
# gain_log=[]
# bitrate_request_log=[]
# cclog=[]
# ttlog=[]
# itlog=[]
# dtlog=[]
# action_log=[]
# ap_log=[]
# state_log=[]
# nstep=args.nstep


# episode_reward = 0
# episode_reward_with_explore=0
# episode_steps = 0
# last_print_explore=0
# last_print=0
# done = False
# user_screen_index=user_location_reset_test()
# action, state=env_reset(user_screen_index)
# reset_flag=1
# ###############################

# while not done:
#     action = agent.select_action(state,evaluate=True)  # Sample action from policy
#     reward, next_state,itime,ttime,icc,dtime,ap_temp= env(action,state,total_numsteps) # Step
#     episode_steps += 1
#     total_numsteps += 1
#     user_screen_index+=1
#     episode_reward += reward
#     state_log.append(state)
#     step_log.append(reward)
#     itlog.append(itime)
#     ttlog.append(ttime)
#     cclog.append(icc.squeeze())
#     action_log.append(action)
#     dtlog.append(dtime)
#     ap_log.append(ap_temp)
#     if episode_steps == test_length:
#         mask = 1
#         done =True
#     else:
#         mask=float(not done)
#     episode_reward_with_explore+= reward
#     state = next_state


# file_id=0
# file_exists=True
# while file_exists:
#     if os.path.isfile('./results/'+args.filename+str(file_id)+str(eta)+'test.pickle'):
#         print('File Exists')
#         file_id+=1
#     else:
#         print('Save_model: ',args.filename+str(file_id))
#         agent.save_model(args.filename+str(file_id))
#         with open('./results/'+args.filename+str(file_id)+str(eta)+'test.pickle', 'wb') as f:
#             pickle.dump([ap_log, step_log, itlog,ttlog,cclog,dtlog], f)
#         file_exists=False