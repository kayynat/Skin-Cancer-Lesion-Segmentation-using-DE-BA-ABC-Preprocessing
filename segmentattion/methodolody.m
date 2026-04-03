clc
close all
clear all
RGBi=imread('G:\My Drive\MS\CODES\[18]4_Base_Paper Code\IMD002.bmp');
figure(1);
imshow(im2bw(rgb2gray(RGBi)));
imshow(RGBi);title('Original RGB Image')



%Represent the RGB image in [0 1] range
I=double(RGBi)/255;

R=I(:,:,1);
G=I(:,:,2);
B=I(:,:,3);

%Hue
numi=1/2*((R-G)+(R-B));
denom=((R-G).^2+((R-B).*(G-B))).^0.5;

%To avoid divide by zero exception add a small number in the denominator
H=acosd(numi./(denom+0.000001));

%If B>G then H= 360-Theta
H(B>G)=360-H(B>G);

%Normalize to the range [0 1]
H=H/360;

%Saturation
S=1- (3./(sum(I,3)+0.000001)).*min(I,[],3);


%Intensity
I=sum(I,3)./3;





%HSI = rgb2hsi(RGBi);                                                                                % R G B -> H S I
% figure(2);
% imshow(RGBi);title('HSI Image')
%enh(:,:,1) = HSI(:,:,1);                                           % Hue reduced by factor Hf
figure(3);
imshow(H);title('H domain Image');
figure(4);
imshow(S);title('S domain Image')
figure(5);
imshow(I);title('I domain Image')


%HSI
HSI=zeros(size(RGBi));
HSI(:,:,1)=H;
HSI(:,:,2)=S;
HSI(:,:,3)=I;



figure,imshow(HSI);title('HSI Image');
% imshow(HSI(:,:,1));title('H domain Image');
% figure(4);
% imshow(HSI(:,:,2));title('S domain Image')
% figure(5);
% imshow(HSI(:,:,3));title('I domain Image')
