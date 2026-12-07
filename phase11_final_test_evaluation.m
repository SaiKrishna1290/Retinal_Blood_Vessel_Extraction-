clc;
clear;
close all;

%% =========================================================
% RETINAL BLOOD VESSEL DETECTION
%
% PHASE 11 - FINAL TEST SET EVALUATION
%
% IMPORTANT:
% Parameters are FROZEN from training.
%
% No optimization is performed on test images.
%
% =========================================================


%% =========================================================
% 1. PROJECT PATH
% ==========================================================

codeFolder = fileparts(mfilename('fullpath'));

projectFolder = fileparts(codeFolder);


%% =========================================================
% 2. DRIVE TEST DATASET
% ==========================================================

imageFolder = fullfile( ...
    projectFolder, ...
    'dataset', ...
    'archive', ...
    'drive-test', ...
    'test', ...
    'images');


manualFolder = fullfile( ...
    projectFolder, ...
    'dataset', ...
    'archive', ...
    'drive-test', ...
    'test', ...
    '1st_manual');


maskFolder = fullfile( ...
    projectFolder, ...
    'dataset', ...
    'archive', ...
    'drive-test', ...
    'test', ...
    'mask');


%% =========================================================
% 3. CHECK FOLDERS
% ==========================================================

fprintf('\n');
fprintf('====================================================\n');
fprintf('        PHASE 11 - FINAL TEST EVALUATION\n');
fprintf('====================================================\n');

fprintf('\nTest image folder:\n%s\n',imageFolder);

fprintf('\nGround truth folder:\n%s\n',manualFolder);

fprintf('\nFOV mask folder:\n%s\n',maskFolder);


if ~isfolder(imageFolder)

    error( ...
        'Test image folder not found:\n%s', ...
        imageFolder);

end


if ~isfolder(manualFolder)

    error( ...
        ['Test ground truth folder not found:\n', ...
         '%s'], ...
        manualFolder);

end


if ~isfolder(maskFolder)

    error( ...
        'Test mask folder not found:\n%s', ...
        maskFolder);

end


%% =========================================================
% 4. LOAD FILES
% ==========================================================

imageFiles = dir( ...
    fullfile(imageFolder,'*.tif'));


manualFiles = dir( ...
    fullfile(manualFolder,'*.gif'));


maskFiles = dir( ...
    fullfile(maskFolder,'*.gif'));


numImages = length(imageFiles);


fprintf('\n====================================================\n');
fprintf('DATASET INFORMATION\n');
fprintf('====================================================\n');

fprintf('\nTest images      : %d\n',numImages);

fprintf('Ground truth     : %d\n',length(manualFiles));

fprintf('FOV masks        : %d\n',length(maskFiles));


if numImages ~= 20

    warning( ...
        'Expected 20 DRIVE test images. Found %d.', ...
        numImages);

end


if length(manualFiles) ~= numImages

    error( ...
        'Number of ground-truth masks does not match images.');

end


if length(maskFiles) ~= numImages

    error( ...
        'Number of FOV masks does not match images.');

end


%% =========================================================
% 5. LOAD FROZEN TRAINING PARAMETER
% ==========================================================

phase7File = fullfile( ...
    projectFolder, ...
    'results', ...
    'phase7_dataset_optimization.mat');


if ~isfile(phase7File)

    error( ...
        ['Phase 7 result not found. ', ...
         'Run Phase 7 first.']);

end


load( ...
    phase7File, ...
    'bestFactor');


fprintf('\n====================================================\n');
fprintf('FROZEN PARAMETER\n');
fprintf('====================================================\n');

fprintf('\nOptimized threshold factor = %.4f\n', ...
    bestFactor);


%% =========================================================
% 6. STORAGE
% ==========================================================

Accuracy = zeros(numImages,1);

Sensitivity = zeros(numImages,1);

Specificity = zeros(numImages,1);

Precision = zeros(numImages,1);

Dice = zeros(numImages,1);

F1 = zeros(numImages,1);

MCC = zeros(numImages,1);


%% Store predictions for later visualization

predictions = cell(numImages,1);

groundTruths = cell(numImages,1);

originalImages = cell(numImages,1);

responses = cell(numImages,1);


%% =========================================================
% 7. PROCESS TEST IMAGES
% ==========================================================

for imageIndex = 1:numImages


    fprintf('\n');
    fprintf('----------------------------------------------------\n');

    fprintf( ...
        'Processing test image %d / %d\n', ...
        imageIndex, ...
        numImages);

    fprintf( ...
        'File: %s\n', ...
        imageFiles(imageIndex).name);


    %% =====================================================
    % READ IMAGE
    % ======================================================

    filename = fullfile( ...
        imageFiles(imageIndex).folder, ...
        imageFiles(imageIndex).name);


    img = im2double( ...
        imread(filename));


    originalImages{imageIndex} = img;


    %% =====================================================
    % GREEN CHANNEL
    % ======================================================

    greenChannel = img(:,:,2);


    %% =====================================================
    % CLAHE
    % ======================================================

    enhancedImage = ...
        adapthisteq(greenChannel);


    %% =====================================================
    % MULTI-SCALE MATCHED FILTER
    % ======================================================

    scales = [1 2 3];

    angles = 0:15:165;


    vesselResponse = ...
        zeros(size(enhancedImage));


    for s = 1:length(scales)


        sigma = scales(s);


        L = ceil(4*sigma);


        [X,Y] = meshgrid( ...
            -L:L, ...
            -L:L);


        %% Matched filter

        kernel = ...
            -exp( ...
            -(X.^2)/(2*sigma^2));


        %% Limit filter length

        kernel( ...
            abs(Y) > 3*sigma) = 0;


        %% Zero mean

        kernel = ...
            kernel - mean(kernel(:));


        %% Normalize

        kernel = ...
            kernel ./ ...
            (sum(abs(kernel(:))) + eps);


        %% Rotate through orientations

        for a = 1:length(angles)


            angle = angles(a);


            rotatedKernel = ...
                imrotate( ...
                kernel, ...
                angle, ...
                'bilinear', ...
                'crop');


            response = ...
                imfilter( ...
                enhancedImage, ...
                rotatedKernel, ...
                'symmetric', ...
                'same');


            %% Keep positive responses

            response(response < 0) = 0;


            %% Maximum response

            vesselResponse = ...
                max( ...
                vesselResponse, ...
                response);


        end

    end


    %% Normalize

    vesselResponse = ...
        mat2gray(vesselResponse);


    %% =====================================================
    % LOAD FOV MASK
    % ======================================================

    fovMask = imread( ...
        fullfile( ...
        maskFiles(imageIndex).folder, ...
        maskFiles(imageIndex).name));


    fovMask = fovMask > 0;


    vesselResponse(~fovMask) = 0;


    %% =====================================================
    % LOAD GROUND TRUTH
    % ======================================================

    groundTruth = imread( ...
        fullfile( ...
        manualFiles(imageIndex).folder, ...
        manualFiles(imageIndex).name));


    groundTruth = groundTruth > 0;


    groundTruth(~fovMask) = 0;


    %% =====================================================
    % OTSU THRESHOLD
    % ======================================================

    otsuThreshold = ...
        graythresh(vesselResponse);


    %% =====================================================
    % FROZEN OPTIMIZED THRESHOLD
    % ======================================================

    optimizedThreshold = ...
        otsuThreshold * bestFactor;


    fprintf( ...
        'Otsu threshold = %.4f\n', ...
        otsuThreshold);


    fprintf( ...
        'Final threshold = %.4f\n', ...
        optimizedThreshold);


    %% =====================================================
    % BINARY SEGMENTATION
    % ======================================================

    prediction = ...
        vesselResponse >= optimizedThreshold;


    prediction(~fovMask) = 0;


    %% =====================================================
    % MORPHOLOGICAL REFINEMENT
    % ======================================================

    prediction = ...
        bwareaopen( ...
        prediction, ...
        10);


    prediction = ...
        imclose( ...
        prediction, ...
        strel('disk',1));


    prediction = ...
        bwmorph( ...
        prediction, ...
        'bridge');


    prediction(~fovMask) = 0;


    %% Save

    predictions{imageIndex} = prediction;

    groundTruths{imageIndex} = groundTruth;

    responses{imageIndex} = vesselResponse;


    %% =====================================================
    % CONFUSION MATRIX
    % ======================================================

    TP = sum( ...
        prediction(:) & ...
        groundTruth(:));


    TN = sum( ...
        ~prediction(:) & ...
        ~groundTruth(:));


    FP = sum( ...
        prediction(:) & ...
        ~groundTruth(:));


    FN = sum( ...
        ~prediction(:) & ...
        groundTruth(:));


    %% =====================================================
    % ACCURACY
    % ======================================================

    Accuracy(imageIndex) = ...
        (TP + TN) / ...
        (TP + TN + FP + FN + eps);


    %% =====================================================
    % SENSITIVITY
    % ======================================================

    Sensitivity(imageIndex) = ...
        TP / ...
        (TP + FN + eps);


    %% =====================================================
    % SPECIFICITY
    % ======================================================

    Specificity(imageIndex) = ...
        TN / ...
        (TN + FP + eps);


    %% =====================================================
    % PRECISION
    % ======================================================

    Precision(imageIndex) = ...
        TP / ...
        (TP + FP + eps);


    %% =====================================================
    % DICE
    % ======================================================

    Dice(imageIndex) = ...
        2*TP / ...
        (2*TP + FP + FN + eps);


    %% =====================================================
    % F1 SCORE
    % ======================================================

    F1(imageIndex) = ...
        2*TP / ...
        (2*TP + FP + FN + eps);


    %% =====================================================
    % MCC
    % ======================================================

    denominator = sqrt( ...
        (TP+FP) * ...
        (TP+FN) * ...
        (TN+FP) * ...
        (TN+FN));


    if denominator == 0

        MCC(imageIndex) = 0;

    else

        MCC(imageIndex) = ...
            ((TP*TN)-(FP*FN)) / ...
            denominator;

    end


    %% =====================================================
    % DISPLAY IMAGE RESULT
    % ======================================================

    fprintf('\nMetrics:\n');

    fprintf( ...
        'Accuracy    = %.4f\n', ...
        Accuracy(imageIndex));

    fprintf( ...
        'Sensitivity = %.4f\n', ...
        Sensitivity(imageIndex));

    fprintf( ...
        'Specificity = %.4f\n', ...
        Specificity(imageIndex));

    fprintf( ...
        'Precision   = %.4f\n', ...
        Precision(imageIndex));

    fprintf( ...
        'Dice        = %.4f\n', ...
        Dice(imageIndex));

    fprintf( ...
        'MCC         = %.4f\n', ...
        MCC(imageIndex));


end


%% =========================================================
% 8. FINAL STATISTICS
% ==========================================================

meanAccuracy = mean(Accuracy);
stdAccuracy = std(Accuracy);


meanSensitivity = mean(Sensitivity);
stdSensitivity = std(Sensitivity);


meanSpecificity = mean(Specificity);
stdSpecificity = std(Specificity);


meanPrecision = mean(Precision);
stdPrecision = std(Precision);


meanDice = mean(Dice);
stdDice = std(Dice);


meanF1 = mean(F1);
stdF1 = std(F1);


meanMCC = mean(MCC);
stdMCC = std(MCC);


%% =========================================================
% 9. DISPLAY FINAL RESULTS
% ==========================================================

fprintf('\n\n');
fprintf('====================================================\n');
fprintf('           FINAL DRIVE TEST RESULTS\n');
fprintf('====================================================\n');


fprintf('\nNumber of test images: %d\n',numImages);


fprintf('\nAccuracy:\n');

fprintf( ...
    'Mean = %.4f\n', ...
    meanAccuracy);

fprintf( ...
    'Std  = %.4f\n', ...
    stdAccuracy);


fprintf('\nSensitivity:\n');

fprintf( ...
    'Mean = %.4f\n', ...
    meanSensitivity);

fprintf( ...
    'Std  = %.4f\n', ...
    stdSensitivity);


fprintf('\nSpecificity:\n');

fprintf( ...
    'Mean = %.4f\n', ...
    meanSpecificity);

fprintf( ...
    'Std  = %.4f\n', ...
    stdSpecificity);


fprintf('\nPrecision:\n');

fprintf( ...
    'Mean = %.4f\n', ...
    meanPrecision);

fprintf( ...
    'Std  = %.4f\n', ...
    stdPrecision);


fprintf('\nDice:\n');

fprintf( ...
    'Mean = %.4f\n', ...
    meanDice);

fprintf( ...
    'Std  = %.4f\n', ...
    stdDice);


fprintf('\nF1 Score:\n');

fprintf( ...
    'Mean = %.4f\n', ...
    meanF1);

fprintf( ...
    'Std  = %.4f\n', ...
    stdF1);


fprintf('\nMCC:\n');

fprintf( ...
    'Mean = %.4f\n', ...
    meanMCC);

fprintf( ...
    'Std  = %.4f\n', ...
    stdMCC);


%% =========================================================
% 10. RESULTS TABLE
% ==========================================================

Metric = {
    'Accuracy'
    'Sensitivity'
    'Specificity'
    'Precision'
    'Dice'
    'F1'
    'MCC'
    };


Mean = [
    meanAccuracy
    meanSensitivity
    meanSpecificity
    meanPrecision
    meanDice
    meanF1
    meanMCC
    ];


Std = [
    stdAccuracy
    stdSensitivity
    stdSpecificity
    stdPrecision
    stdDice
    stdF1
    stdMCC
    ];


FinalResults = table( ...
    Metric, ...
    Mean, ...
    Std);


fprintf('\n====================================================\n');
fprintf('             FINAL RESULTS TABLE\n');
fprintf('====================================================\n\n');

disp(FinalResults);


%% =========================================================
% 11. PERFORMANCE BAR GRAPH
% ==========================================================

figure( ...
    'Name', ...
    'Final Test Performance', ...
    'NumberTitle', ...
    'off');


bar(Mean);


grid on;


ylabel('Mean Performance');


title( ...
    'Final Performance on DRIVE Test Set');


xticklabels({ ...
    'Accuracy', ...
    'Sensitivity', ...
    'Specificity', ...
    'Precision', ...
    'Dice', ...
    'F1', ...
    'MCC'});


xtickangle(45);


%% =========================================================
% 12. DICE DISTRIBUTION
% ==========================================================

figure( ...
    'Name', ...
    'Dice Across Test Images', ...
    'NumberTitle', ...
    'off');


plot( ...
    1:numImages, ...
    Dice, ...
    '-o', ...
    'LineWidth',2);


hold on;


yline( ...
    meanDice, ...
    '--', ...
    'LineWidth',2);


grid on;


xlabel('Test Image');


ylabel('Dice Score');


title( ...
    'Dice Score Across DRIVE Test Images');


legend( ...
    'Individual Dice', ...
    'Mean Dice', ...
    'Location','best');


%% =========================================================
% 13. BEST AND WORST IMAGE
% ==========================================================

[bestDice,bestIndex] = max(Dice);

[worstDice,worstIndex] = min(Dice);


fprintf('\n====================================================\n');
fprintf('             IMAGE-WISE ANALYSIS\n');
fprintf('====================================================\n');


fprintf('\nBest image:\n');

fprintf( ...
    '%s\n', ...
    imageFiles(bestIndex).name);

fprintf( ...
    'Dice = %.4f\n', ...
    bestDice);


fprintf('\nWorst image:\n');

fprintf( ...
    '%s\n', ...
    imageFiles(worstIndex).name);

fprintf( ...
    'Dice = %.4f\n', ...
    worstDice);


%% =========================================================
% 14. DISPLAY BEST RESULT
% ==========================================================

figure( ...
    'Name', ...
    'Best Test Result', ...
    'NumberTitle', ...
    'off');


subplot(1,3,1);

imshow(originalImages{bestIndex});

title('Original');


subplot(1,3,2);

imshow(groundTruths{bestIndex});

title('Ground Truth');


subplot(1,3,3);

imshow(predictions{bestIndex});

title(sprintf( ...
    'Prediction (Dice=%.3f)', ...
    bestDice));


%% =========================================================
% 15. DISPLAY WORST RESULT
% ==========================================================

figure( ...
    'Name', ...
    'Worst Test Result', ...
    'NumberTitle', ...
    'off');


subplot(1,3,1);

imshow(originalImages{worstIndex});

title('Original');


subplot(1,3,2);

imshow(groundTruths{worstIndex});

title('Ground Truth');


subplot(1,3,3);

imshow(predictions{worstIndex});

title(sprintf( ...
    'Prediction (Dice=%.3f)', ...
    worstDice));


%% =========================================================
% 16. SAVE FINAL RESULTS
% ==========================================================

outputFile = fullfile( ...
    projectFolder, ...
    'results', ...
    'phase11_final_test_results.mat');


save( ...
    outputFile, ...
    'FinalResults', ...
    'Accuracy', ...
    'Sensitivity', ...
    'Specificity', ...
    'Precision', ...
    'Dice', ...
    'F1', ...
    'MCC', ...
    'meanAccuracy', ...
    'stdAccuracy', ...
    'meanSensitivity', ...
    'stdSensitivity', ...
    'meanSpecificity', ...
    'stdSpecificity', ...
    'meanPrecision', ...
    'stdPrecision', ...
    'meanDice', ...
    'stdDice', ...
    'meanF1', ...
    'stdF1', ...
    'meanMCC', ...
    'stdMCC', ...
    'bestFactor');


fprintf('\n====================================================\n');
fprintf('PHASE 11 COMPLETED SUCCESSFULLY\n');
fprintf('====================================================\n');


fprintf('\nFinal results saved to:\n');

fprintf('%s\n',outputFile);