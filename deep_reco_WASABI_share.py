import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import scipy.io as sio
import matplotlib.pyplot as plt
import numpy as np
import time
from sklearn.metrics import mean_squared_error
import os
from schedulefree import RAdamScheduleFree
from early_stopping_pytorch import EarlyStopping
#%%
dtype = torch.DoubleTensor

# Use GPU if available (otherwise use CPU)
if torch.cuda.is_available():
    device = 'cuda'
    print("GPU found and will be used")
else:
    device = 'cpu'
    "GPU was not found. Using CPU"
    
#%%
signal_point_indices_col = {
    51: np.arange(51),

    46: np.array([
        0,1,2,3,5,6,7,8,9,10,11,13,14,15,16,17,18,19,
        20,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,
        37,39,40,41,42,43,44,45,46,47,48,49
    ]),

    41: np.array([
        0,1,3,4,5,6,7,9,10,11,13,14,15,16,17,19,
        20,21,23,24,25,26,27,29,30,31,32,33,35,36,
        37,38,39,40,42,43,44,45,46,48,49
    ]),

    36: np.array([
        0,1,3,4,6,7,9,10,12,13,15,16,18,19,
        21,22,24,25,26,28,29,30,32,33,34,36,
        37,38,39,41,42,43,45,46,47,49
    ]),

    31: np.array([
        0,2,3,5,7,8,10,12,13,15,17,18,20,22,23,
        25,27,28,30,31,33,34,36,37,39,41,42,44,
        45,47,48
    ]),

    26: np.array([
        0,2,4,6,8,10,13,15,17,19,21,23,
        25,
        27,29,30,32,34,36,37,39,41,43,45,46,48
    ]),

    21: np.array([
        0,3,5,7,10,13,15,17,20,23,
        25,
        27,30,32,34,36,39,41,43,45,48
    ]),

    16: np.array([
        0,4,7,11,14,18,21,
        25,
        28,31,33,36,39,42,44,47
    ]),

    11: np.array([0,5,10,15,20,25,30,35,40,45,50])
}
#%%
# Schedule iterations
sched_iter = 51#61#18

# Training properties
learning_rate = 0.0001
batch_size = 1000
num_epochs = 250
num_nodes=300

matfilename='/Users/apple/Desktop/WASABIF_manuscript/WASABIF_public/ExpectedFiles/dict_WASABIF.mat'
dict_learn='dict'

training_data = sio.loadmat(matfilename)[dict_learn]
full_sched_iter = training_data['sig'][0][0].shape[0]

signal_point_indices = signal_point_indices_col[51]

signal_point_indices = np.asarray(signal_point_indices, dtype=int)
if np.any(signal_point_indices < 0) or np.any(signal_point_indices >= full_sched_iter):
    raise ValueError("signal_point_indices contains an out-of-range signal point.")
sched_iter = signal_point_indices.size


#%%
def normalize_range(original_array, original_min, original_max, new_min, new_max):
    """ Normalizing data to a new range (e.g. to [-1, 1] or [1, 1])
    :param original_array:   input array
    :param original_min: current minimum (array, can be derived from a larger sample)
    :param original_max: current max (array, can be derived from a larger sample)
    :param new_min: new minimum (float)
    :param new_max: new maximum (float)
    :return: normalized array
    """
    a = original_min
    b = original_max
    c = new_min
    d = new_max
    return (original_array - a) / (b - a) * (d - c) + c


def un_normalize_range(normalized_array, original_min, original_max, new_min, new_max):
    """ Un-normalizing data to its original range (e.g. to [0, 1400])
    :param normalized_array:  normalized array
    :param original_min: minimum value (array, can be derived from a larger sample)
    :param original_max: current max (array, can be derived from a larger sample)
    :param new_min: new minimum (float)
    :param new_max: new maximum (float)
    :return: original array
    """
    a = original_min
    b = original_max
    c = new_min
    d = new_max
    return (normalized_array - c) / (d - c) * (b - a) + a


def select_signal_points(sig):
    return sig[signal_point_indices, :]


def select_image_signal_points(I_sig_reshape):
    raw_signal = I_sig_reshape[:, 1:]
    return raw_signal[:, signal_point_indices]


def l2_normalize_numpy(signal, axis, eps=None):
    if eps is None:
        eps = np.finfo(float).eps
    norm = np.linalg.norm(signal, axis=axis, keepdims=True)
    return np.divide(signal, norm, out=np.zeros_like(signal, dtype=float), where=norm > eps)


def l2_normalize_torch(signal, dim=1):
    norm = torch.linalg.vector_norm(signal, ord=2, dim=dim, keepdim=True)
    return signal / norm.clamp_min(torch.finfo(signal.dtype).eps)

#%%
# Organizing the training data
class Dataset(Dataset):
    def __init__(self,matfilename,dicttype,usage_rate):        
        training_data = sio.loadmat(matfilename)[dicttype]
        
        dict_size=training_data['t1w'][0][0][:, 0].size
        dict_size_used=round(dict_size*usage_rate)
        
        self.t1w_list = training_data['t1w'][0][0][0:dict_size_used, 0]
        self.t2w_list = training_data['t2w'][0][0][0:dict_size_used, 0]
        self.fss_list = training_data['fss'][0][0][0:dict_size_used, 0]
        self.kssw_list = training_data['kssw'][0][0][0:dict_size_used, 0].astype(float)
        self.B0h_list = training_data['B0h'][0][0][0:dict_size_used, 0]
        self.B1h_list = training_data['B1h'][0][0][0:dict_size_used, 0].astype(float)
        
        sig = select_signal_points(training_data['sig'][0][0][:,0:dict_size_used])

        # 2-norm normalization of the dictionary signals
        self.norm_sig_list = l2_normalize_numpy(sig, axis=0) #l2 normalization
        self.sig_list = sig

        # Training dictionary size
        self.len = training_data['t1w'][0][0][0:dict_size_used, 0].size
        print("There are " + str(self.len) + " entries in the training dictionary")

    def __len__(self):
        return self.len

    def __getitem__(self, index):
        t1w = self.t1w_list[index]
        t2w = self.t2w_list[index]
        fss = self.fss_list[index]
        kssw = self.kssw_list[index]
        B0h = self.B0h_list[index]
        B1h = self.B1h_list[index]
        
        norm_sig = self.norm_sig_list[:, index]
        sig=self.sig_list[:, index]
        
        return t1w, t2w, fss, kssw, B0h, B1h, norm_sig, sig


    
#%% Model architecture
class Network(nn.Module):

    def __init__(self):
        super(Network, self).__init__()
        self.l1 = nn.Linear(sched_iter, num_nodes).type(dtype)
        self.bn1=nn.BatchNorm1d(num_nodes).type(dtype)
        self.relu1 = nn.ReLU().type(dtype)
        self.l2 = nn.Linear(num_nodes, num_nodes).type(dtype)
        self.bn2=nn.BatchNorm1d(num_nodes).type(dtype)
        self.relu2 = nn.ReLU().type(dtype)
        self.l3 = nn.Linear(num_nodes, num_nodes).type(dtype)
        self.bn3=nn.BatchNorm1d(num_nodes).type(dtype)
        self.relu3 = nn.ReLU().type(dtype)
        self.l4 = nn.Linear(num_nodes, 2).type(dtype)
        self.sigm = nn.Sigmoid().type(dtype)

    def forward(self, x):
        x = self.l1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.l2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.l3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        x = self.l4(x)
        x = self.sigm(x)
        return x

#%%
# Calculating the min and max fs and ksw for the entire dictionary (will be used for normalization later)
temp_data = sio.loadmat(matfilename)[dict_learn]

min_t1w = np.min(temp_data['t1w'][0][0])
max_t1w = np.max(temp_data['t1w'][0][0])
min_t2w = np.min(temp_data['t2w'][0][0])
max_t2w = np.max(temp_data['t2w'][0][0])
min_fss = np.min(temp_data['fss'][0][0])
min_kssw = np.min(temp_data['kssw'][0][0].astype(float))
max_fss = np.max(temp_data['fss'][0][0])
max_kssw = np.max(temp_data['kssw'][0][0].astype(float))
min_B0h = np.min(temp_data['B0h'][0][0].astype(float))
max_B0h = np.max(temp_data['B0h'][0][0].astype(float))
min_B1h = np.min(temp_data['B1h'][0][0].astype(float))
max_B1h = np.max(temp_data['B1h'][0][0].astype(float))

min_param_tensor = torch.tensor(
    np.hstack((min_B0h, min_B1h)),
    requires_grad=False
).type(dtype)
max_param_tensor = torch.tensor(
    np.hstack((max_B0h, max_B1h)),
    requires_grad=False
).type(dtype)

del temp_data, min_B0h, max_B0h, min_B1h, max_B1h, min_t1w, max_t1w, min_t2w, max_t2w, min_fss, max_fss, min_kssw, max_kssw
#%%
# Initializing the reconstruction network
reco_net = Network()#.to(device)

# Setting optimizer
optimizer = RAdamScheduleFree(reco_net.parameters(),eps=1e-8,weight_decay=1e-03,betas=(0.9978989978466574,0.999))#t2ss2e-5 fullで最適化

# Loading the training dataset
dataset = Dataset(matfilename, dict_learn, 1)

loss_per_epoch = np.zeros(num_epochs)
loss_per_epoch_var = np.zeros(num_epochs)

#%%
n_train_ratio = 95 # 学習データに使用する割合
n_test=600

n_train = int((len(dataset) -n_test)* n_train_ratio / 100)
n_val   = int((len(dataset)-n_test) - n_train)
train, val,test= torch.utils.data.random_split(dataset, [n_train, n_val,n_test]) # 学習データと検証データに分割

# Data Loader
train_loader = DataLoader(dataset=train, batch_size=batch_size, shuffle=True, num_workers=0,drop_last=True)
val_loader = DataLoader(dataset=val, batch_size=batch_size)
test_loader = DataLoader(dataset=test,batch_size=300,shuffle=True)

#%%
# Storing current time
t0 = time.time()
early_stopping=EarlyStopping(patience=20,verbose=True)
#   Training loop   #
# ################# #
if __name__ == '__main__':
 for epoch in range(num_epochs):
    print('Epoch {}/{}'.format(epoch + 1, num_epochs))

    # Cumulative loss
    cum_loss = 0
    cum_loss_val = 0.0
    counter = np.nan
    counter_var = np.nan
    reco_net.train()
    optimizer.train()

    for counter, dict_params in enumerate(train_loader, 0):
        cur_t1w, cur_t2w, cur_fss, cur_kssw, cur_B0h, cur_B1h, cur_norm_sig, cur_sig = dict_params

        target = torch.stack((cur_B0h, cur_B1h), dim=1)
        target = normalize_range(original_array=target, original_min=min_param_tensor,
                                 original_max=max_param_tensor, new_min=0, new_max=1).to(device)

        # Adding noise to the input signals (trajectories)
        noiselevel = 0.03
        std=torch.unsqueeze(torch.mean(cur_sig,dim=1)*noiselevel,1) 
        cur_sig=cur_sig+torch.normal(mean=0,std=std.expand(-1,sched_iter)).type(dtype)
        noised_sig=l2_normalize_torch(cur_sig, dim=1)
        
       
        # Forward step
        prediction = reco_net(noised_sig.to(device))
        loss = torch.mean((prediction - target) ** 2)

        # Backward step
        optimizer.zero_grad()
        loss.backward()

        # Optimization step
        optimizer.step()

        # Storing Cumulative loss
        cum_loss += loss.item()
    
    
    for counter_var, dict_params_var in enumerate(val_loader,0):
        reco_net.eval()
        
        cur_t1w_var, cur_t2w_var, cur_fss_var, cur_kssw_var, cur_B0h_var, cur_B1h_var, cur_norm_sig_var, cur_sig_var = dict_params_var

        target_var = torch.stack((cur_B0h_var, cur_B1h_var), dim=1)
        target_var = normalize_range(original_array=target_var, original_min=min_param_tensor,
                                 original_max=max_param_tensor, new_min=0, new_max=1).to(device)

        prediction_var = reco_net(cur_norm_sig_var.to(device))

        loss_var = torch.mean((prediction_var - target_var) ** 2)

        # Storing Cumulative loss
        cum_loss_val += loss_var.item()


    # Average loss for this epoch
    loss_per_epoch[epoch] = cum_loss / (counter + 1)
    loss_per_epoch_var[epoch]=cum_loss_val/(counter_var+1)
    print('Loss = {}'.format(loss_per_epoch[epoch]))
    print('Validation Loss = {}'.format(loss_per_epoch_var[epoch]))
    print('=====')
    early_stopping(loss_per_epoch_var[epoch], reco_net)
    if early_stopping.early_stop:
        print("Early stopping triggered")
        break


# Displaying the runtime:
RunTime = time.time() - t0
print("")
if RunTime < 60:  # if less than a minute
    print('Total Training time: ' + str(RunTime) + ' sec')
elif RunTime < 3600:  # if less than an hour
    print('Total Training time: ' + str(RunTime / 60.0) + ' min')
else:  # If took more than an hour
    print('Total Training time: ' + str(RunTime / 3600.0), ' hour')


#%%
def addnoise(signal,snr_dB):
 signal_average=torch.mean(signal)
 signal_average_dB=20*torch.log10(signal_average)
 noise_dB=signal_average_dB-snr_dB
 noise_sd=10**(noise_dB/20)
 mean_noise=0
 #noise=torch.normal(mean=mean_noise,std=noise_sd,size=(8, 30))
 noise=torch.normal(mean=mean_noise,std=noise_sd,size=(signal.size()[0], sched_iter))
 noised_signal=signal+noise

 return noised_signal
#%%
def reference_range(reference):
 return np.max(reference) - np.min(reference)


B0_HZ_PER_PPM = 42.5764 * 3
B1_PERCENT_PER_AU = 100


def b0_to_hz(values):
 return values * B0_HZ_PER_PPM


def b1_to_percent(values):
 return values * B1_PERCENT_PER_AU


def convert_b0_b1_units(prediction_values):
 converted = np.array(prediction_values, copy=True)
 converted[:, 0] = b0_to_hz(converted[:, 0])
 converted[:, 1] = b1_to_percent(converted[:, 1])
 return converted


def getnrmse (cur_B0h_rep,cur_B1h_rep,prediction_rep):
 nrmse_rep=np.zeros(2)
 rmse_rep=np.zeros(2)
 B0h_rep=b0_to_hz(cur_B0h_rep.detach().numpy())
 prediction_rep_converted=convert_b0_b1_units(prediction_rep)
 rmse_B0h_rep=mean_squared_error(B0h_rep,prediction_rep_converted[:,0],squared=False)
 rmse_rep[0]=rmse_B0h_rep
 nrmse_rep[0]=100*rmse_B0h_rep/reference_range(B0h_rep)
 
 B1h_rep=b1_to_percent(cur_B1h_rep.detach().numpy())
 rmse_B1h_rep=mean_squared_error(B1h_rep,prediction_rep_converted[:,1],squared=False)
 rmse_rep[1]=rmse_B1h_rep
 nrmse_rep[1]=100*rmse_B1h_rep/reference_range(B1h_rep)
 return nrmse_rep


#%%  Testing Model

SNR_assumed=40;

Iter=iter(test_loader)
cur_t1w_t, cur_t2w_t, cur_fss_t, cur_kssw_t, cur_B0h_t,cur_B1h_t,cur_norm_sig_t, cur_sig_t=next(Iter)

cur_norm_sig_t_noised=addnoise(cur_norm_sig_t,SNR_assumed);
prediction = reco_net(cur_norm_sig_t_noised)
prediction = un_normalize_range(prediction, original_min=min_param_tensor.to(device),
                                 original_max=max_param_tensor.to(device), new_min=0, new_max=1)
prediction=prediction.detach().numpy()
prediction_converted=convert_b0_b1_units(prediction)


B0h_t=b0_to_hz(cur_B0h_t.numpy()[:,np.newaxis])
B1h_t=b1_to_percent(cur_B1h_t.numpy()[:,np.newaxis])


rmse_B0h = np.sqrt(mean_squared_error(B0h_t,prediction_converted[:,0]))
nrmse_B0h=100*rmse_B0h/reference_range(B0h_t)

rmse_B1h = np.sqrt(mean_squared_error(B1h_t,prediction_converted[:,1]))
nrmse_B1h=100*rmse_B1h/reference_range(B1h_t)


fig = plt.figure(figsize = (10,6), facecolor='lightblue')

ax1 = fig.add_subplot(1, 2, 1)
ax2 = fig.add_subplot(1, 2, 2)

ax1.plot(B0h_t,prediction_converted[:,0],".")
ax2.plot(B1h_t,prediction_converted[:,1],".")

font_dict = dict(style="normal",size=9)
maxParam=max_param_tensor.to(device).detach().numpy()

ax1.set_xlabel("B0h_Gtruth (Hz)")
ax1.set_ylabel("Prediction (Hz)")
ax2.set_xlabel("B1h_Gtruth (%)")
ax2.set_ylabel("Prediction (%)")

plt.subplots_adjust(wspace=0.4, hspace=1.6)
plt.show()

#%% Imaging numerical phantom 2D

elapsed_times = []

image_dir = os.path.join("/Users/apple/Desktop/WASABIF_manuscript/WASABIF_public/ExpectedFiles")
matfilename = os.path.join(image_dir, "phantom_share.mat")
Filename = os.path.join(image_dir, "quant_phantom_share.mat")


print("Processing:", matfilename)

training_data = sio.loadmat(matfilename)

I_sig = training_data['I_sig'].astype(float)





I_sig_reshape = np.reshape(I_sig, (256 * 256,full_sched_iter+1), order='F')
m0 = I_sig_reshape[:, [0]]
I_sig_reshape_norm = np.divide(
    select_image_signal_points(I_sig_reshape),
    m0,
    out=np.zeros((256 * 256, sched_iter), dtype=float),
    where=m0 != 0
)
I_sig_reshape_norm = np.nan_to_num(I_sig_reshape_norm, nan=0.0, posinf=0.0, neginf=0.0)
I_sig_reshape_norm = l2_normalize_numpy(I_sig_reshape_norm, axis=1)
I_sig_reshape_norm = np.nan_to_num(I_sig_reshape_norm, nan=0.0, posinf=0.0, neginf=0.0)





import time
start = time.perf_counter() #計測開始

I_sig_tensor = torch.from_numpy(I_sig_reshape_norm.astype(float)).clone()

prediction=reco_net(I_sig_tensor)


prediction = un_normalize_range(prediction, original_min=min_param_tensor.to(device),
                                 original_max=max_param_tensor.to(device), new_min=0, new_max=1)
prediction=prediction.detach().numpy()


end = time.perf_counter() #計測終了
elapsed_time = end - start
elapsed_times.append(elapsed_time)
print(elapsed_time) # 87.97(秒→分に直し、小数点以下の桁数を指定して出力)


original_min=min_param_tensor.detach().numpy()
original_max=max_param_tensor.detach().numpy()
#original_max[1]=0.02


quant_maps=np.zeros((256,256,2))

for num in range (2):
    quant_maps[:,:,num]= np.reshape(prediction[:, num], (256, 256), order='F')
    #plt.imshow(quant_map,cmap='gray', vmin=original_min[num], vmax=original_max[num])
    #plt.show()

fig = plt.figure(figsize = (10,6), facecolor='lightblue')

#グラフを描画するsubplot領域を作成。
ax1 = fig.add_subplot(2, 2, 1)
ax2 = fig.add_subplot(2, 2, 2)

#各subplot領域にデータを渡す
im1=ax1.imshow(quant_maps[:,:,0],cmap='gray', vmin=original_min[0], vmax=original_max[0])
im2=ax2.imshow(quant_maps[:,:,1],cmap='gray', vmin=original_min[1], vmax=original_max[1])

fig.colorbar(im1, ax=ax1)
fig.colorbar(im2, ax=ax2)



# export quant_maps to .mat file
import scipy.io

List = quant_maps

Dictionary = {
  'quant_maps' : List,

}


scipy.io.savemat(Filename, Dictionary)
print("Saved:", Filename)

if elapsed_times:
    print("Average processing time:", np.mean(elapsed_times), "sec")




