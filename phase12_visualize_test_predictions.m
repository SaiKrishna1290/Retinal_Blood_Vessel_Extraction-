clc;
clear;
close all;

%% =========================================================
% PHASE 12
% Visualize Final Test Predictions
% =========================================================

projectRoot = 'C:\Users\sai krishna\Documents\Retinal_Blood_Vessel_Project';

testImageFolder = fullfile(projectRoot, ...
    'dataset', 'archive', 'drive-test', 'test', 'images');

testMaskFolder = fullfile(projectRoot, ...
    'dataset', 'archive', 'drive-test', 'test', 'mask');

predictionFolder = fullfile(projectRoot, ...
    'results', 'test_predictions');

%% ---------------------------------------------------------
% Find test images
% ---------------------------------------------------------

imageFiles = dir(fullfile(testImageFolder, '*.tif'));

fprintf('Number of test images: %d\n', length(imageFiles));

if length(imageFiles) ~= 20
    warning('Expected 20 test images.');
end

%% ---------------------------------------------------------
% Images to visualize
% ---------------------------------------------------------

selectedImages = [1 5 10 15 20];

%% =========================================================
% VISUALIZATION
% =========================================================

for k = 1:length(selectedImages)

    idx = selectedImages(k);

    fprintf('\nProcessing test image %d...\n', idx);

    %% -----------------------------------------------------
    % Read retinal image
    % -----------------------------------------------------

    imageName = imageFiles(idx).name;

    img = imread(fullfile(testImageFolder, imageName));

    %% -----------------------------------------------------
    % Extract filename without extension
    % Example:
    % 01_test.tif
    % becomes:
    % 01_test
    % -----------------------------------------------------

    [~, baseName, ~] = fileparts(imageName);

    %% -----------------------------------------------------
    % Find corresponding FOV mask
    %
    % DRIVE naming:
    % 01_test.tif
    % 01_test_mask.gif
    % -----------------------------------------------------

    maskFile = fullfile(testMaskFolder, ...
        [baseName '_mask.gif']);

    %% If GIF does not exist, try TIF
    if ~isfile(maskFile)

        maskFile = fullfile(testMaskFolder, ...
            [baseName '_mask.tif']);

    end

    %% If still not found, search automatically
    if ~isfile(maskFile)

        possibleMasks = dir(fullfile(testMaskFolder, ...
            [baseName '*']));

        if isempty(possibleMasks)

            error(['FOV mask not found for image: ' imageName]);

        end

        maskFile = fullfile(testMaskFolder, ...
            possibleMasks(1).name);

    end

    fprintf('FOV mask: %s\n', maskFile);

    %% -----------------------------------------------------
    % Read FOV mask
    % -----------------------------------------------------

    fovMask = imread(maskFile);

    if size(fovMask,3) > 1
        fovMask = fovMask(:,:,1);
    end

    fovMask = logical(fovMask);

    %% -----------------------------------------------------
    % Read final prediction
    % -----------------------------------------------------

    predictionFile = fullfile(predictionFolder, ...
        sprintf('%d.png', idx));

    if ~isfile(predictionFile)

        error(['Prediction not found: ' predictionFile]);

    end

    prediction = imread(predictionFile);

    if size(prediction,3) > 1
        prediction = prediction(:,:,1);
    end

    prediction = prediction > 0;

    %% -----------------------------------------------------
    % Display results
    % -----------------------------------------------------

    figure('Color','w', ...
        'Name',sprintf('DRIVE Test Image %d',idx), ...
        'NumberTitle','off');

    %% Original image
    subplot(1,3,1);

    imshow(img);

    title(sprintf('Test Image %d',idx));

    %% FOV mask
    subplot(1,3,2);

    imshow(fovMask);

    title('FOV Mask');

    %% Final prediction
    subplot(1,3,3);

    imshow(prediction);

    title('Final Vessel Prediction');

end

%% =========================================================
% COMPLETION MESSAGE
% =========================================================

fprintf('\n');
fprintf('=================================================\n');
fprintf('PHASE 12 COMPLETED\n');
fprintf('=================================================\n');

fprintf('Visualized test images: ');

fprintf('%d ', selectedImages);

fprintf('\n');