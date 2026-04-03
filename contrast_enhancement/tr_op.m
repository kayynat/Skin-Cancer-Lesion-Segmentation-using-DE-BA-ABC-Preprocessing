function o = tr_op(global_mean,B,C,im_size,image,a,b,c,k)
%function to compute transformed image and its cost value as well

%compute transformed image
global_std = std2(image);
g = zeros(im_size);
x=C+b;
w=k.*global_mean;
K=w./x;
g=K.*(image-(c*B))+(B.^a);

%compute cost value
image = g;
entropy_image = entropy (image);
a = edge(image,'sobel');
h_s = im_size(1);
v_s = im_size(2);
edge_pix = sum(sum(a));
enh = sobel_enh_conv(image);
edge_intensity = sum(enh(:));
o = (log10(log10(edge_intensity))) * (edge_pix* (entropy_image)) / (h_s*v_s);
% o = (global_std*(log(log(edge_intensity)))* (edge_pix* (entropy_image))/(h_s*v_s))^(1/3);








