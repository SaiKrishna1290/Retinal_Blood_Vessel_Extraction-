clc;
clear;
close all;

%% =========================================================
% RETINAL BLOOD VESSEL DETECTION
% PHASE 9 - HYBRID FUSION WEIGHT OPTIMIZATION
%
% Vhybrid = alpha * Matched
%         + (1-alpha) * Hessian
%
% Uses all DRIVE training images.
% =========================================================

%% =========================================================
% PROJECT PATH
% ==========================================================

codeFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(codeFolder);

%% DRIVE folders

imageFolder = fullfile(projectFolder, ...
    'dataset', 'archive', ...
    'drive-train', 'training', 'images');

manualFolder = fullfile(projectFolder, ...
    'dataset', 'archive', ...
    'drive-train', 'training', '1st_manual');

maskFolder = fullfile(projectFolder, ...
    'dataset', 'archive', ...
    'drive-train', 'training', 'mask');

%% =========================================================
% LOAD DATASET
% ==========================================================

imageFiles = dir(fullfile(imageFolder, '*.tif'));
manualFiles = dir(fullfile(manualFolder, '*.gif'));
maskFiles = dir(fullfile(maskFolder, '*.gif'));

numImages = length(imageFiles);

fprintf('\n============================================\n');
fprintf('   PHASE 9 - FUSION WEIGHT OPTIMIZATION\n');
fprintf('============================================\n');

fprintf('\nTraining images: %d\n', numImages);

%% =========================================================
% LOAD OPTIMAL THRESHOLD FACTOR FROM PHASE 7
% ==========================================================

phase7File = fullfile( ...
    projectFolder, ...
    'results', ...
    'phase7_dataset_optimization.mat');

if isfile(phase7File)

    load(phase7File, 'bestFactor');

    fprintf('Phase 7 threshold factor = %.2f\n', ...
        bestFactor);

else

    warning(['Phase 7 result not found. ', ...
        'Using threshold factor = 0.80']);

    bestFactor = 0.80;

end

%% =========================================================
% FUSION WEIGHTS
% ==========================================================

alphaValues = 0:0.1:1.0;

numAlpha = length(alphaValues);

%% =========================================================
% STORAGE
% ==========================================================

allDice = zeros(numImages, numAlpha);

allSensitivity = zeros(numImages, numAlpha);

allPrecision = zeros(numImages, numAlpha);

allSpecificity = zeros(numImages, numAlpha);

%% =========================================================
% PROCESS ALL TRAINING IMAGES
% ==========================================================

for imageIndex = 1:numImages

    fprintf('\n--------------------------------------------\n');

    fprintf('Processing image %d / %d\n', ...
        imageIndex, numImages);

    %% -----------------------------------------------------
    % LOAD IMAGE
    % ------------------------------------------------------

    filename = fullfile( ...
        imageFiles(imageIndex).folder, ...
        imageFiles(imageIndex).name);

    img = im2double(imread(filename));

    %% -----------------------------------------------------
    % GREEN CHANNEL
    % ------------------------------------------------------

    greenChannel = img(:,:,2);

    %% -----------------------------------------------------
    % CLAHE
    % ------------------------------------------------------

    enhancedImage = adapthisteq(greenChannel);

    %% =====================================================
    % PART A - MATCHED FILTER
    % ======================================================

    scales = [1 2 3];

    angles = 0:15:165;

    matchedResponse = zeros(size(enhancedImage));

    for s = 1:length(scales)

        sigma = scales(s);

        L = ceil(4*sigma);

        [X,Y] = meshgrid(-L:L, -L:L);

        kernel = -exp( ...
            -(X.^2)/(2*sigma^2));

        kernel(abs(Y) > 3*sigma) = 0;

        kernel = kernel - mean(kernel(:));

        kernel = kernel ./ ...
            (sum(abs(kernel(:))) + eps);

        for a = 1:length(angles)

            angle = angles(a);

            rotatedKernel = imrotate( ...
                kernel, ...
                angle, ...
                'bilinear', ...
                'crop');

            response = imfilter( ...
                enhancedImage, ...
                rotatedKernel, ...
                'symmetric', ...
                'same');

            response(response < 0) = 0;

            matchedResponse = max( ...
                matchedResponse, ...
                response);

        end

    end

    matchedResponse = mat2gray(matchedResponse);

    %% =====================================================
    % PART B - HESSIAN VESSELNESS
    % ======================================================

    hessianResponse = zeros(size(enhancedImage));

    hessianScales = [1 2 3];

    for s = 1:length(hessianScales)

        sigma = hessianScales(s);

        %% Gaussian smoothing

        smoothed = imgaussfilt( ...
            enhancedImage, sigma);

        %% Image gradients

        [Ix,Iy] = gradient(smoothed);

        %% Second derivatives

        [Ixx,Ixy] = gradient(Ix);

        [~,Iyy] = gradient(Iy);

        %% Hessian matrix properties

        traceH = Ixx + Iyy;

        determinantH = ...
            Ixx .* Iyy - Ixy.^2;

        discriminant = sqrt( ...
            max(traceH.^2 - ...
            4*determinantH,0));

        lambda1 = ...
            (traceH + discriminant)/2;

        lambda2 = ...
            (traceH - discriminant)/2;

        %% Order eigenvalues

        swapIndex = ...
            abs(lambda1) > abs(lambda2);

        temp = lambda1(swapIndex);

        lambda1(swapIndex) = ...
            lambda2(swapIndex);

        lambda2(swapIndex) = temp;

        %% Vessel condition

        vesselMask = lambda2 < 0;

        %% Eigenvalue ratio

        Rb = abs(lambda1) ./ ...
            (abs(lambda2) + eps);

        %% Vesselness

        beta = 0.5;

        vesselness = exp( ...
            -(Rb.^2)/(2*beta^2));

        vesselness(~vesselMask) = 0;

        vesselness = mat2gray(vesselness);

        hessianResponse = max( ...
            hessianResponse, ...
            vesselness);

    end

    hessianResponse = mat2gray(hessianResponse);

    %% =====================================================
    % LOAD FOV MASK
    % ======================================================

    fovMask = imread(fullfile( ...
        maskFiles(imageIndex).folder, ...
        maskFiles(imageIndex).name));

    fovMask = fovMask > 0;

    %% =====================================================
    % LOAD GROUND TRUTH
    % ======================================================

    groundTruth = imread(fullfile( ...
        manualFiles(imageIndex).folder, ...
        manualFiles(imageIndex).name));

    groundTruth = groundTruth > 0;

    groundTruth(~fovMask) = 0;

    %% =====================================================
    % OTSU THRESHOLD BASE
    % ======================================================

    %% Use Otsu on the matched response as baseline

    otsuThreshold = graythresh(matchedResponse);

    threshold = ...
        otsuThreshold * bestFactor;

    %% =====================================================
    % TEST ALL ALPHA VALUES
    % ======================================================

    for k = 1:numAlpha

        alpha = alphaValues(k);

        %% Hybrid response

        hybridResponse = ...
            alpha * matchedResponse + ...
            (1-alpha) * hessianResponse;

        hybridResponse = ...
            mat2gray(hybridResponse);

        hybridResponse(~fovMask) = 0;

        %% Binary segmentation

        prediction = ...
            hybridResponse >= threshold;

        prediction(~fovMask) = 0;

        %% Remove small regions

        prediction = bwareaopen( ...
            prediction, 10);

        %% Morphological closing

        prediction = imclose( ...
            prediction, ...
            strel('disk',1));

        %% Bridge small gaps

        prediction = bwmorph( ...
            prediction,'bridge');

        prediction(~fovMask) = 0;

        %% =================================================
        % CONFUSION MATRIX
        % ==================================================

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

        %% =================================================
        % METRICS
        % ==================================================

        allDice(imageIndex,k) = ...
            2*TP / ...
            (2*TP + FP + FN + eps);

        allSensitivity(imageIndex,k) = ...
            TP / ...
            (TP + FN + eps);

        allPrecision(imageIndex,k) = ...
            TP / ...
            (TP + FP + eps);

        allSpecificity(imageIndex,k) = ...
            TN / ...
            (TN + FP + eps);

    end

    fprintf('Best Dice: %.4f\n', ...
        max(allDice(imageIndex,:)));

end

%% =========================================================
% DATASET-WIDE AVERAGES
% ==========================================================

meanDice = mean(allDice,1);

meanSensitivity = ...
    mean(allSensitivity,1);

meanPrecision = ...
    mean(allPrecision,1);

meanSpecificity = ...
    mean(allSpecificity,1);

stdDice = ...
    std(allDice,0,1);

%% =========================================================
% RESULTS TABLE
% ==========================================================

ResultsTable = table( ...
    alphaValues', ...
    meanDice', ...
    stdDice', ...
    meanSensitivity', ...
    meanPrecision', ...
    meanSpecificity', ...
    'VariableNames', { ...
    'Alpha', ...
    'MeanDice', ...
    'StdDice', ...
    'MeanSensitivity', ...
    'MeanPrecision', ...
    'MeanSpecificity'});

fprintf('\n============================================\n');
fprintf('        FUSION OPTIMIZATION RESULTS\n');
fprintf('============================================\n\n');

disp(ResultsTable);

%% =========================================================
% FIND BEST ALPHA
% ==========================================================

[bestMeanDice,bestIndex] = ...
    max(meanDice);

bestAlpha = ...
    alphaValues(bestIndex);

fprintf('\n============================================\n');
fprintf('       OPTIMAL FUSION WEIGHT\n');
fprintf('============================================\n');

fprintf('Best alpha       : %.2f\n', ...
    bestAlpha);

fprintf('Matched weight   : %.2f\n', ...
    bestAlpha);

fprintf('Hessian weight   : %.2f\n', ...
    1-bestAlpha);

fprintf('Mean Dice        : %.4f\n', ...
    bestMeanDice);

fprintf('Std Dice         : %.4f\n', ...
    stdDice(bestIndex));

fprintf('Mean Sensitivity : %.4f\n', ...
    meanSensitivity(bestIndex));

fprintf('Mean Precision   : %.4f\n', ...
    meanPrecision(bestIndex));

fprintf('Mean Specificity : %.4f\n', ...
    meanSpecificity(bestIndex));

%% =========================================================
% PLOT
% ==========================================================

figure( ...
    'Name','Fusion Weight Optimization', ...
    'NumberTitle','off');

plot(alphaValues, ...
     meanDice, ...
     '-o', ...
     'LineWidth',2);

hold on;

plot(alphaValues, ...
     meanSensitivity, ...
     '-s', ...
     'LineWidth',2);

plot(alphaValues, ...
     meanPrecision, ...
     '-^', ...
     'LineWidth',2);

plot(alphaValues, ...
     meanSpecificity, ...
     '-d', ...
     'LineWidth',2);

grid on;

xlabel('\alpha');

ylabel('Mean Performance');

title('Hybrid Fusion Weight Optimization');

legend( ...
    'Mean Dice', ...
    'Mean Sensitivity', ...
    'Mean Precision', ...
    'Mean Specificity', ...
    'Location','best');

%% =========================================================
% SAVE
% ==========================================================

save(fullfile(projectFolder, ...
    'results', ...
    'phase9_fusion_results.mat'), ...
    'ResultsTable', ...
    'bestAlpha', ...
    'bestMeanDice', ...
    'stdDice', ...
    'meanDice', ...
    'meanSensitivity', ...
    'meanPrecision', ...
    'meanSpecificity', ...
    'alphaValues', ...
    'bestFactor');

fprintf('\nPhase 9 results saved successfully.\n');

fprintf('\n============================================\n');
fprintf('PHASE 9 COMPLETED\n');
fprintf('============================================\n');