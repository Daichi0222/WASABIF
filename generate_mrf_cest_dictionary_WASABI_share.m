function dict = generate_mrf_cest_dictionary_WASABI_share(seq_fn, param_fn, yaml_struct, num_workers,dict)

script_fp=pwd;
seq_fn_  = fullfile(script_fp, 'acq_protocol_.seq');

%% read .yaml file
PMEX = readSimulationParameters(param_fn);
numComb=length(dict.t1w);

%% check adc events in seq file for allocation
seq = mr.Sequence();
seq.read(seq_fn);
numADC = 0; % loop through sequence and check for ADC blocks -> number of images
for cBlock= 1:numel(seq.blockEvents)
     if ~isempty(seq.getBlock(cBlock).adc)
         numADC = numADC+1;
     end
 end
disp(['Found ' num2str(numADC) 'ADC events in seq file.']);

seq.write(seq_fn_);
seq_spare = mr.Sequence();
seq_spare.read(seq_fn_);

%% check number of pools for M indexing
nTotalPools = 1;
if isfield(PMEX, 'CESTPool')
    nTotalPools = nTotalPools + numel(PMEX.CESTPool);
end

%% Set up parallel pool
if isempty(gcp('nocreate'))
        pp = parcluster;
        pp.NumWorkers = num_workers;
else
    pp = gcp; 
end

%% distribute combinations across workers
numWorkers = pp.NumWorkers;
combIds = 1:numComb;
workerIds = mat2cell(combIds(:), diff(fix(linspace(0, numComb, numWorkers+1))), 1);

%% start parallel dictionary generation
tic

parfor w = 1:pp.NumWorkers

    PMEX_local = PMEX;
    dict_local = dict;

    pulseqcestmex('init', PMEX_local, seq_fn);
    waterSignalPar{w} = zeros(numADC,numel(workerIds{w}));
    
    idx = 1;
    for c = workerIds{w}(:)'
        pulseqcestmex('init', PMEX_local, seq_fn);

        PMEX_local.WaterPool.R1 = 1.0/dict_local.t1w(c);
        PMEX_local.WaterPool.R2 = 1.0/dict_local.t2w(c);
 
        PMEX_local.MTPool.f = dict_local.fss(c);
        PMEX_local.MTPool.k = dict_local.kssw(c);

        PMEX_local.Scanner.relB1 = dict_local.B1h(c);
        PMEX_local.Scanner.B0Inhomogeneity = -dict_local.B0h(c);
      
        PMEX_local.M=[0;0;1;PMEX_local.MTPool.f];
        
        pulseqcestmex('update', PMEX_local);
        Mout_single = pulseqcestmex('run');
        waterSignalPar{w}(:,idx) = sqrt(Mout_single(1,:).^2+Mout_single(2,:).^2);
        
        idx = idx+1;

    end
    pulseqcestmex('close');
end

toc
%% Save signal in dict
dict.sig = cell2mat(waterSignalPar);
