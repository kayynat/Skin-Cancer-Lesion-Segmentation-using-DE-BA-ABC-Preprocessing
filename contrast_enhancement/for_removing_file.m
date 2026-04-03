clc
close all
clear all

% Specify the main directory
mainDirectory = 'E:\PH2Dataset\PH2 Dataset images';

% Get a list of all subdirectories in the main directory
subdirectories = dir(fullfile(mainDirectory, '*'));


 %Loop through each subdirectory
for i = 4:length(subdirectories)
    
    % Check if the name ends with '_roi' and is a directory
    if subdirectories(i).isdir && endsWith(strcat(subdirectories(i).name, '_roi'),'_roi')
        % Construct the full path to the directory
        directoryToRemove = fullfile(mainDirectory, subdirectories(i).name, strcat(subdirectories(i).name,'_roi'))
        % Remove the directory and its contents
        rmdir(directoryToRemove, 's');
        
        % Display a message indicating the removal
        disp(['Removed directory: ' directoryToRemove]);
    end
end



