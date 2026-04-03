clc; 
close all; 
clear all;
%tic
%%---------disp('Step-1->Initialization...');
%% Hue and Saturation Reduction/Enancing Factors
Hf = 1; Sf = 2;
path = 'E:\Datasets\PH2Dataset\Training\';
savepath = 'E:\Datasets\PH2Dataset\ConvertedTraining\';
imagefiles = dir(strcat(path,'*.bmp'));
nfiles = length(imagefiles)
for iii = 70:nfiles
    rng('shuffle','twister')
    %% Image Acquisition %%
    fileName = imagefiles(iii).name
    RGBi = imread(strcat(path,fileName));
    %% PreProcessing (resize and Histogram equalization)
    RGBi = imresize(RGBi,[256 256]);
    RGBis=histeq(histeq(histeq(RGBi)));
    
 
    %% Color Transformation (RGB to HSI)
    % baldHuang %
    HSI = rgb2hsi(RGBis);                                                                                % R G B -> H S I
    %imshow(HSI);
    enh(:,:,1) = HSI(:,:,1) * Hf; %apply Hue Reduction                                          % Hue reduced by factor Hf
    enh(:,:,2) = HSI(:,:,2) * Sf; %apply Saturation Reduction                                          % Saturation reduced by factor Sf
    enh(:,:,3) = HSI(:,:,3);                                                % Use intensity image for enhancement    
    HSI3 = enh(:,:,3);
    image = histeq(enh(:,:,3)); %apply Histogram equalization to Intensity Reduction
    
    %% paramters for Differential Evolution
    deIter=100;
    pop_size=30;                                                            % set population size
    Pr = 0.2;                                                               % 0.2 Probability 
    F = 0.8;                                                                % 0.8 Scaling Factor 0 -> 2
    nd = 4; 
    lb = [0   0   0   0.5];                                                 % lb -> [a b c k]
    ub = [1.6 0.5 0.8 1.5];                                                 % ub -> [a b c k]
    v = zeros(pop_size,nd);                                                 % v     -> donor vector
    u = zeros(pop_size,nd);                                                 % u     -> trial vector
    del = randi(nd,[pop_size 1]);                                           % delta -> randomly selected variable locations
    rv = rand(pop_size,nd);                                                 % random vector for crossover 

    %% Local/Global Mean & STD %%
    global_mean = mean(image(:));                                           % global_mean
    im_size = size(image);                                                  % im_size
    B = mean_n(image);                                                      % B
    C = std_n(image,B);   

    %% GENERATE INITIAL POPULATION  %%
    %product for upper & addition  for lower bound
    a = (ub(1) - lb(1)).*rand(pop_size,1) + lb(1);     
    b = (ub(2) - lb(2)).*rand(pop_size,1) + lb(2);     
    c = (ub(3) - lb(3)).*rand(pop_size,1) + lb(3);     
    k = (ub(4) - lb(4)).*rand(pop_size,1) + lb(4);     
    x(1:pop_size,:) = [a,b,c,k];

    %% FIND INITIAL FITNESS VALUES FOR ENTIRE POPULATION %%
    fitness = zeros(1,pop_size);
    for iter= 1:pop_size
        fitness(iter) = -tr_op(global_mean,B,C,im_size,image,...
            a(iter),b(iter),c(iter),k(iter));
    end
    %--------------disp('Step-2->Step DE...');
    %% Differential Evolution (DE) %%
    for loopde = 1:deIter
        for j = 1:pop_size
            candidate = [1:j-1 j+1:pop_size];                               % Pick 3 parents indexes
            ri = candidate(randperm(pop_size-1,5));
            X1 = x(ri(1),:);  X2 = x(ri(2),:);  X3 = x(ri(3),:);  
    %         X4 = par(r(4),:); X5 = par(r(5),:);
    %         Xbest = par(g,:);  
            %mutant vector
    %         v(j,:) = Xbest + F*(X1-X2);
            v(j,:) = X1 + F*(X2-X3);
    %         v(j,:) = X1 + F*(X2-X3) + F*(X4-X5);
            %recombination to generate offspring
            for i = 1:nd
                if (rv(j,i) <= Pr || del(j) == i)
                    u(j,i) = v(j,i);                                              
                else
                    u(j,i) = x(j,i);
                end
            end
        end
        for j=1:pop_size
            u(j,:) = min(ub,u(j,:));                                        % bounding -> bounding a, b, c, k as per lb & ub
            u(j,:) = max(lb,u(j,:));
            % selection -> recompute fitness value of offsprings   
            new_fitness = -tr_op(global_mean,B,C,im_size,image,...
                u(j,1),u(j,2),u(j,3),u(j,4));
            if(new_fitness <= fitness(j))
                x(j,:) = u(j,:);
%                 x(j,:)
                fitness(j) = new_fitness;
            end
        end
    end
    %-------------disp('Step-3->Step BA...');
    %% Bat Algo Initialisation %%
    maxIter = 100;                                                          % number of iterations
    dim = 4;                                                                % number of dimension
    ro = 0.4;                                                               % pulse rate
    fmin = 0.1;                                                             % minimum frequency
    fmax = 2;                                                               % maximum frequency
    A=rand(pop_size,1);                                                     % loudness for each BAT
    r=rand(pop_size,1);                                                     % pulse emission rate for each BAT
    lb = [0    0    0  0.5];                                                % lower boundaries (a,b,c,k)
    ub = [1.5  0.5  1  1.5];                                                % upper boundaries (a,b,c,k)
    alpha = 0.5;                                                            % 0 < alpha < 1
    gamma = 0.9;                                                            % rand(0,1)
    f=zeros(pop_size,1);                                                    % Frequency
    ve=zeros(pop_size,dim);                                                  % Velocities

    %% FIND BEST FITNESS VALUES FOR ENTIRE POPULATION %%
    [bestfit,index] = min(fitness);                                         % find the initial best fitness value,
    bestsol = x(index,:);                                                   % find the initial best solution for best fitness value

    %% BAT Algorithm (BA) %%
    iter=1;vold = ve(1,:);
    while iter<=maxIter

        for ii=1:size(x)
            beta = rand;                                                    % rand(0,1)
            f(ii)=fmin + ( fmax - fmin ) * beta;                            % randomly chose the frequency
            ve(ii,:) = vold + (x(ii,:) - bestsol) * f(ii);                % update the velocity
            vold = ve(ii,:);
            x(ii,:) = x(ii,:) + ve(ii,:);
            % Apply simple bounds/limits
            
%             Flag4up=x(ii,:)>ub;
%             Flag4low=x(ii,:)<lb;
%             x(ii,:)=(x(ii,:).*(~(Flag4up+Flag4low)))...
%                 +ub.*Flag4up+lb.*Flag4low;
            if rand>r(ii)
                eps=-1+(1-(-1))*rand;                                       % The factor 0.001 limits the step sizes of random walks
                x(ii,:)=bestsol+eps*mean(A);
            end
            fitnessnew = -tr_op(global_mean,B,C,im_size,image,...
                x(ii,1),x(ii,2),x(ii,3),x(ii,4));
            % Update if the solution improves, or not too loud
            if (fitnessnew<=fitness(ii)) && (rand<A(ii)) 
                fitness(ii)=fitnessnew;
                A(ii)=alpha*A(ii);
                r(ii)=ro*(1-exp(-gamma*iter));
            end
            x(ii,:) = min(ub,x(ii,:));                                        % bounding -> bounding a, b, c, k as per lb & ub
            x(ii,:) = max(lb,x(ii,:));
            if fitnessnew<=bestfit
                bestsol=x(ii,:);
%                 bestsol
                bestfit=fitnessnew;
            end
        end
        iter=iter+1;
    end

    %% ABC Algorithm Parameters
    Np = 30;                                                                % Population Size
    T = 100;                                                                 % No. of Iterations    
    limit = 5;                                                              % Permissible Number of Failures    

    %% Starting of ABC
%     f = NaN(Np,1);                                                          % Vector to store the objective function value of the population                             
    fit = NaN(Np,1);                                                        % Vector to store the fitness function value of the population
    trial = NaN(Np,1);                                                      % Initialisation of the Trial Vector

    D = length(lb);                                                         % Determining the number of decision variables in the problem

    P = x;                                                                  % Population Inheritence
    f = fitness';                                                            % Fitness Inheritence
    
%     P = repmat(lb,Np,1) + repmat((ub-lb),Np,1).*rand(Np,D);

    for p = 1:Np
%         f(p) = -tr_op(global_mean,B,C,im_size,image,...
%             P(p,1),P(p,2),P(p,3),P(p,4));                                   % Evaluating the Objective Function Calue
        fit(p) = calFit(f(p));                                              % Evaluating the Fitness Function Value
    end
    %------------disp('BAT Solution Set:');
    [bestobj, ind] = min(f);                                                % Determine and Memorise the Best Objective Value
    bestsol = P(ind,:);                                                     % Determine and Memorise the Besst Solution
    
    %----------------disp('Step-4->Step ABC...');
    for t = 1:T
        
        %% Employed Bee Phase
        for i = 1:Np
            [trial, P, fit, f] = genNewSol(lb, ub, Np, i, P, fit, ...
                trial, f, D, global_mean, B ,C, im_size, image);
        end
        
        %% Onlooker Bee Phase
        probability = 0.9 * (fit/max(fit)) + 0.1;
        
        m = 0; n = 1;
        
        while (m < Np)
            if(rand < probability(n))
                [trial, P, fit, f] = genNewSol(lb, ub, Np, n, P, fit, ...
                    trial, f, D, global_mean, B ,C, im_size, image);
                m = m + 1;
            end
            n = mod(n, Np) + 1;
        end
        
        [bestobj, ind] = min([f; bestobj]);
        combinedSol = [P; bestsol];
        bestsol = combinedSol(ind,:);
        
        %% Scout Bee Phase
        [val, ind] = max(trial);
        
        if (val > limit)
            trial(ind) = 0;
            P(ind,:) = lb + (ub-lb).*rand(1,D);
            f(ind) = -tr_op(global_mean,B,C,im_size,image,...
            P(ind,1),P(ind,2),P(ind,3),P(ind,4));
            fit(ind) = calFit(f(ind));
        end
    end
    
    [bestobj, ind] = min([f; bestobj]);
    combinesSol = [P; bestsol];
    %--------------disp('ABC Solution Set:');
    bestsol = combinedSol(ind,:);
     
    %------------------disp('Step-5->Results...');    
    %close all
    %% Enhanced Intensity Channel
    enh(:,:,3) = trans(image,...
        bestsol(1),bestsol(2),bestsol(3),bestsol(4) );
    %% H S I -> R G B
    enhRGB = histeq(hsi2rgb(enh)); % HSI to RGB and then histogram equalization      
    %toc
    %{
    figure; subplot(2,2,1); imshow(RGBi); title('Original RGB');
    subplot(2,2,2); imshow(enhRGB); title('Enhanced RGB');
    subplot(2,2,3); imshow(HSI3); title('Intensity Dim');
    subplot(2,2,4); imshow(enh(:,:,3)); title('Enhanced Intensity Dim');
    %}
    
    %savefig(strcat(savepath,fileName,'_1.fig'))
    %figure; subplot(1,2,1); imhist(rgb2gray(RGBis));  
    %subplot(1,2,2); imhist(rgb2gray(enhRGB));
    %savefig(strcat(savepath,fileName,'_2.fig'))
    %figure; imshow(enhRGB);
    %savefig(strcat(savepath,imagefiles(iii).name,'_enh.fig'))
    %imwrite(RGBis, strcat(savepath,fileName));
    imwrite(enhRGB, strcat(savepath,'enh_',imagefiles(iii).name));
end