clc
close all
clear all

file=dir('E:\Datasets\ISIC2018\GT\');
for i=3:size(file,1)
    s='E:\Datasets\ISIC2018\GT\';
    s1='E:\Datasets\ISIC2018\ResizedGT\';
    f=imread([s file(i).name]);
    f=imresize(f, [256 256]);
    strcat(s1,file(i).name)
    imwrite(f,strcat(s1,file(i).name));
end