%% Load Phantom Dicom Data and Save as .mat file
clear;clc;

dicompath=strcat("/Users/apple/Desktop/WASABIF_manuscript/WASABIF_public/DICOM/");
I_sig=torikomi(dicompath);V=I_sig;
filename=strcat("/Users/apple/Desktop/WASABIF_manuscript/WASABIF_public/ExpectedFiles/phantom_share.mat");
save(filename, 'I_sig');

%% Functions
function V = torikomi(foldername)
list=dir(foldername);
countim=0;
for k =1:length(list)
countim=countim+count(list(k).name,'IM_');
end

V=zeros(256,256,countim);
for k=1:countim
filename=num2str(k,'IM_%04d');
filepath=append(foldername,filename);
V(:,:,k)=dicomread(filepath);
end
% Load dicom metadata, Rescale values
V_info=dicominfo(filepath);
RS=V_info.RescaleSlope;
RI=V_info.RescaleIntercept;
V=V*RS+RI;
sliceViewer(V)

end
