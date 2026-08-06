%% Dictionary Generation
clear;clc;

script_fp=pwd;
yaml_fn = fullfile(script_fp, 'scenario.yaml');
seq_fn  = fullfile(script_fp, 'acq_protocol.seq');
dict_fn = fullfile(script_fp, 'dict.mat');

%% Write the yaml-file
% Small description
yaml_struct.description = 'A parameter file for WASABIF experiment';


% Water_pool
yaml_struct.water_pool.t1 = 1084 ./ 1000; %vary t1 (s)
yaml_struct.water_pool.t2 = 69 ./ 1000; % vary t2 (s)
yaml_struct.water_pool.f = 1;%(%/100) 1-fs-fss ni suru in generate_mrf_cest_dictionary20230624

% MT pool
yaml_struct.mt_pool.t1 = 1084 ./ 1000;  % fix solute t1
yaml_struct.mt_pool.t2 =9.1/(1000*1000);%9.1*10e-6;%0.01/1000;% 0.04/1000;%0.04/1000;%10*10^-6;%0.01/1000;%0.00004;%0.00006;%0.1 ./ 1000; % fix solute t2
yaml_struct.mt_pool.k  = 23;  % vary solute excjhabge rate (Hz)
yaml_struct.mt_pool.f  = 13.9/100; % solute concentration * protons / water concentration (%/100)
yaml_struct.mt_pool.dw = -2.5;  % fixed solute exchange rate at 3 ppm
yaml_struct.mt_pool.lineshape = 'Lorentzian';  % single quotation nomi, Please use "None", "Lorentzian" or "SuperLorentzian"

yaml_struct.scale          = 1;
yaml_struct.reset_init_mag = 0;
yaml_struct.b0       = 3.0;         % [T]
yaml_struct.gamma    = 42.5764*2*pi;%267.5153;  % [rad / uT]
yaml_struct.b0_inhom = 0;
yaml_struct.rel_b1   = 1;
yaml_struct.verbose = 0;             % no unneccessary console log wished
yaml_struct.max_pulse_samples = 100; % block pulses are only 1 sample anyways

% Write the file
yaml.WriteYaml(yaml_fn, yaml_struct);


%%  Edit dict; Water and MT parameters are varied
num_samples = 50000;

dict=struct;

% Try to quantify B0, B1 in broader range of parameters
t1w_min=400*10^-3;t1w_max=4000*10^-3;
t2w_min=1*10^-3;t2w_max=3000*10^-3;
kssw_min=1;kssw_max=100;
fss_min=0;fss_max=14*10^-2;

B0h_min=-0.5;B0h_max=0.5;
B1h_min=0.6;B1h_max=1.2;


minvec=[t1w_min,t2w_min,kssw_min, fss_min,B0h_min,B1h_min];
maxvec=[t1w_max,t2w_max,kssw_max, fss_max,B0h_max,B1h_max];

[dict_temp,~]=lhsdesign_modified(num_samples,minvec,maxvec);

delind=find(dict_temp(:,1)<dict_temp(:,2));
dict_temp(delind,:)=[];

dict.t1w=dict_temp(:,1);
dict.t2w=dict_temp(:,2);
dict.kssw=dict_temp(:,3);
dict.fss=dict_temp(:,4);
dict.B0h=dict_temp(:,5);
dict.B1h=dict_temp(:,6);


%% Edit dict; Water and MT parameters are fixed excepting 1　 fixed B0, B1
num_samples = 101;
num_samples_total=num_samples*4;

dict_rep=struct;

dict_rep.t1w=ones(num_samples_total,1)*1084/1000;
dict_rep.t2w=ones(num_samples_total,1)*69/1000;
dict_rep.kssw=ones(num_samples_total,1)*23;
dict_rep.fss=ones(num_samples_total,1)*13.9/100;
dict_rep.B0h=ones(num_samples_total,1)*0;
dict_rep.B1h=ones(num_samples_total,1)*1;
numComb=length(dict_rep.B0h);

dict_rep.t1w(1:num_samples,1)=linspace(minvec(1),maxvec(1),num_samples);
dict_rep.t2w(num_samples+1:num_samples*2,1)=linspace(minvec(2),maxvec(2),num_samples);
dict_rep.kssw(num_samples*2+1:num_samples*3,1)=linspace(minvec(3),maxvec(3),num_samples);
dict_rep.fss(num_samples*3+1:num_samples*4,1)=linspace(minvec(4),maxvec(4),num_samples);

dict_rep.t1w(1:num_samples,1)=linspace(0.1,10,num_samples);
dict_rep.t2w(num_samples+1:num_samples*2,1)=linspace(0.01,10,num_samples);
dict_rep.kssw(num_samples*2+1:num_samples*3,1)=linspace(0,100,num_samples);
dict_rep.fss(num_samples*3+1:num_samples*4,1)=linspace(0,50/100,num_samples);


%% Edit dict; fixed Water and MT parameters, varied B0, B1
num_samples = 125;
num_samples_total=num_samples*4;

dict_test=struct;

dict_test.t1w=ones(num_samples_total,1)*1084/1000;
dict_test.t2w=ones(num_samples_total,1)*69/1000;
dict_test.kssw=ones(num_samples_total,1)*23;
dict_test.fss=ones(num_samples_total,1)*14/100;
dict_test.B0h=lhsdesign_modified(num_samples_total,-0.5,0.5);
dict_test.B1h=lhsdesign_modified(num_samples_total,0.8,1.0);
numComb=length(dict_test.B0h);

%% scanner limits
lims =  mr.opts('MaxGrad',40,'GradUnit','mT/m',...
   'MaxSlew',130,'SlewUnit','T/m/s', ...
   'rfRingdownTime', 30e-6, 'rfDeadTime', 100e-6, 'rfRasterTime',1e-6);
%% Write the seq file for WASABI test20260116 WASABIF
seq_defs.tp            = 5*10^-3;%1.56;%2.56   ; %2.56 pulse duration [s]
seq_defs.B1rms=3.7;%3.7;%[uT]

seq_defs.Trec          =  0.2-5*1e-3;%0.16;%3;%0.5;
seq_defs.Trec_M0          =  seq_defs.Trec;%3;% delay before m0 readout [s]
seq_defs.n_pulses      =1 ; % number of pulse
seq_defs.M0_offset     = -300   ; % dummy m0 offset [ppm]
seq_defs.offsets_ppm   = [seq_defs.M0_offset,-2:0.08:2];%[seq_defs.M0_offset, linspace(-2,2,31)];   % offset vector [ppm]
seq_defs.num_meas      = numel(seq_defs.offsets_ppm)   ;        % number of repetition
seq_defs.Tsat          = seq_defs.tp;
seq_defs.B0            = 3.0        ; % B0 [T]
[~, seqid] = fileparts(seq_fn);
seq_defs.seq_id_string = seqid    ;% unique seq id

% setting spoiler gradient
seq_defs.spoiling=1;

% gamma
gyroRatio_hz  = 42.5764;            % for H [Hz/uT]
gyroRatio_rad = gyroRatio_hz*2*pi;  % [rad/uT]

fa_sat     = seq_defs.B1rms*gyroRatio_rad*seq_defs.tp; % flip angle of sat pulse
satPulse = mr.makeBlockPulse(fa_sat,'Duration',seq_defs.tp);

fa_ex=10;
imagingPulse = mr.makeBlockPulse(deg2rad(fa_ex), 'Duration', 2.1e-3);%60

TE=5*10^-3;
%% loop through zspec offsets WASABI Mxy
seq = SequenceSBB();
currentOffsetHz  = seq_defs.offsets_ppm*seq_defs.B0*gyroRatio_hz;
for currentOffset = currentOffsetHz
    if currentOffset == seq_defs.M0_offset*seq_defs.B0*gyroRatio_hz
        if seq_defs.Trec_M0 > 0
            seq.addBlock(mr.makeDelay(seq_defs.Trec_M0));
        end
    else
        if seq_defs.Trec > 0 
            seq.addBlock(mr.makeDelay(seq_defs.Trec)); % recovery time
        end
    end

    % add single pulse
    satPulse.freqOffset = currentOffset; % set freuqncy offset of the pulse
    seq.addBlock(satPulse) % add sat pulse
    
    if seq_defs.spoiling % spoiling before readout
        seq.addSpoilerGradients(lims);
    end
    seq.addBlock(imagingPulse)
    seq.addBlock(mr.makeDelay(TE));
    seq.addPseudoADCBlock(); % readout trigger event
end

% write definitions
def_fields = fieldnames(seq_defs);
for n_id = 1:numel(def_fields)
    seq.setDefinition(def_fields{n_id}, seq_defs.(def_fields{n_id}));
end

seq.write(seq_fn);

%% Run the dictionary generation
 num_workers = 10; % Threads 
 disp(['Assuming ',num2str(num_workers), ' threads are available'])
 dict_test = generate_mrf_cest_dictionary_WASABI_share(seq_fn, yaml_fn, yaml_struct, num_workers,dict_test);

%%
x_Zspec_ppm=seq_defs.offsets_ppm(2:end);
for k = 1:1:1
%filename=num2str(dict_test.B1h(k));
%filepath=append("/Users/apple/Desktop/WASABIF_ResearchMeeting20250519/Plots/",filename,'_B1h.png');

plot(x_Zspec_ppm,dict_test.sig(2:end,k)/dict_test.sig(1,k));
%fig=plot(x_Zspec_ppm,dict_test.sig(2:end,k));
%%legend(num2str(dict.B1h(k)));
ylim([0 1]);
%saveas(gcf,filepath)
end

%plot(dict_test.sig(:,1));

%%
 num_workers = 10; % Threads 
 disp(['Assuming ',num2str(num_workers), ' threads are available'])
 dict = generate_mrf_cest_dictionary_WASABI_share(seq_fn, yaml_fn, yaml_struct, num_workers,dict);

%% 
num_workers = 8; % Threads
disp(['Assuming ',num2str(num_workers), ' threads are available'])
dict_rep = generate_mrf_cest_dictionary_WASABI_share(seq_fn, yaml_fn, yaml_struct, num_workers,dict_rep);



%% normalize dict.signals

dict.sig=dict.sig(2:end,:)./dict.sig(1,:);
dict_rep.sig=dict_rep.sig(2:end,:)./dict_rep.sig(1,:);
dict_test.sig=dict_test.sig(2:end,:)./dict_test.sig(1,:);


%% save yaml and seq data to dict
sim_data=struct;
sim_data.Time=string(datetime);
sim_data.PMEX=yaml_struct;
sim_data.ACQPARAMS=seq_defs;
sim_data.SEQ=seq;
dict.sim_data=sim_data;

filename=strcat("/Users/apple/Desktop/WASABIF_manuscript/WASABIF_public/ExpectedFiles/dict_WASABIF.mat");
save(filename, 'dict','dict_test','dict_rep');