clc;
clear;
close all;

%% =========================================================
% RETINAL BLOOD VESSEL DETECTION
%
% PHASE 10
% BASELINE vs PROPOSED METHOD
%
% BASELINE:
% Green -> CLAHE -> Matched Filter -> Otsu -> Morphology
%
% PROPOSED:
% Green -> CLAHE -> Multi-scale Matched Filter
%        -> Dataset-optimized threshold -> Morphology
%
% =========================================================

%% =========================================================
% PROJECT PATH
% ==========================================================

codeFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(codeFolder);

%% DRIVE TRAINING DATA

imageFolder = fullfile( ...
    projectFolder, ...
    'dataset', ...
    'archive', ...
    'drive-train', ...
    'training', ...
    'images');

manualFolder = fullfile( ...
    projectFolder, ...
    'dataset', ...
    'archive', ...
    'drive-train', ...
    'training', ...
    '1st_manual');

maskFolder = fullfile( ...
    projectFolder, ...
    'dataset', ...
    'archive', ...
    'drive-train', ...
    'training', ...
    'mask');

%% =========================================================
% LOAD FILES
% ==========================================================

imageFiles = dir(fullfile(imageFolder,'*.tif'));
manualFiles = dir(fullfile(manualFolder,'*.gif'));
maskFiles = dir(fullfile(maskFolder,'*.gif'));

numImages = length(imageFiles);

fprintf('\n');
fprintf('====================================================\n');
fprintf('       PHASE 10 - BASELINE VS PROPOSED\n');
fprintf('====================================================\n');

fprintf('\nTraining images: %d\n',numImages);

%% =========================================================
% LOAD OPTIMIZED THRESHOLD FACTOR
% ==========================================================

phase7File = fullfile( ...
    projectFolder, ...
    'results', ...
    'phase7_dataset_optimization.mat');

if ~isfile(phase7File)

    error(['Phase 7 result not found. ', ...
        'Run phase7_dataset_optimization first.']);

end

load(phase7File,'bestFactor');

fprintf('\nOptimized threshold factor = %.4f\n', ...
    bestFactor);

%% =========================================================
% STORAGE
% ==========================================================

baselineDice = zeros(numImages,1);
baselineSensitivity = zeros(numImages,1);
baselineSpecificity = zeros(numImages,1);
baselinePrecision = zeros(numImages,1);
baselineMCC = zeros(numImages,1);

proposedDice = zeros(numImages,1);
proposedSensitivity = zeros(numImages,1);
proposedSpecificity = zeros(numImages,1);
proposedPrecision = zeros(numImages,1);
proposedMCC = zeros(numImages,1);

%% =========================================================
% PROCESS ALL TRAINING IMAGES
% ==========================================================

for imageIndex = 1:numImages

    fprintf('\n--------------------------------------------\n');
    fprintf('Image %d / %d\n', ...
        imageIndex,numImages);

    %% =====================================================
    % READ IMAGE
    % ======================================================

    filename = fullfile( ...
        imageFiles(imageIndex).folder, ...
        imageFiles(imageIndex).name);

    img = im2double(imread(filename));

    %% =====================================================
    % GREEN CHANNEL
    % ======================================================

    greenChannel = img(:,:,2);

    %% =====================================================
    % CLAHE
    % ======================================================

    enhancedImage = adapthisteq( ...
        greenChannel);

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

        [X,Y] = meshgrid(-L:L,-L:L);

        kernel = ...
            -exp( ...
            -(X.^2)/(2*sigma^2));

        kernel(abs(Y) > 3*sigma) = 0;

        kernel = ...
            kernel - mean(kernel(:));

        kernel = ...
            kernel ./ ...
            (sum(abs(kernel(:))) + eps);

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

            response(response < 0) = 0;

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
    % FOV MASK
    % ======================================================

    fovMask = imread( ...
        fullfile( ...
        maskFiles(imageIndex).folder, ...
        maskFiles(imageIndex).name));

    fovMask = fovMask > 0;

    vesselResponse(~fovMask) = 0;

    %% =====================================================
    % GROUND TRUTH
    % ======================================================

    groundTruth = imread( ...
        fullfile( ...
        manualFiles(imageIndex).folder, ...
        manualFiles(imageIndex).name));

    groundTruth = groundTruth > 0;

    groundTruth(~fovMask) = 0;

    %% =====================================================
    % STANDARD OTSU THRESHOLD
    % ======================================================

    otsuThreshold = ...
        graythresh(vesselResponse);

    %% =====================================================
    % METHOD A - BASELINE
    % ======================================================

    baseline = ...
        vesselResponse >= otsuThreshold;

    baseline(~fovMask) = 0;

    %% Morphology

    baseline = ...
        bwareaopen( ...
        baseline,10);

    baseline = ...
        imclose( ...
        baseline, ...
        strel('disk',1));

    baseline = ...
        bwmorph( ...
        baseline,'bridge');

    baseline(~fovMask) = 0;

    %% =====================================================
    % METHOD B - PROPOSED
    % ======================================================

    optimizedThreshold = ...
        otsuThreshold * bestFactor;

    proposed = ...
        vesselResponse >= optimizedThreshold;

    proposed(~fovMask) = 0;

    %% Morphology

    proposed = ...
        bwareaopen( ...
        proposed,10);

    proposed = ...
        imclose( ...
        proposed, ...
        strel('disk',1));

    proposed = ...
        bwmorph( ...
        proposed,'bridge');

    proposed(~fovMask) = 0;

    %% =====================================================
    % BASELINE METRICS
    % ======================================================

    TP = sum( ...
        baseline(:) & groundTruth(:));

    TN = sum( ...
        ~baseline(:) & ~groundTruth(:));

    FP = sum( ...
        baseline(:) & ~groundTruth(:));

    FN = sum( ...
        ~baseline(:) & groundTruth(:));

    %% Dice

    baselineDice(imageIndex) = ...
        2*TP / ...
        (2*TP + FP + FN + eps);

    %% Sensitivity

    baselineSensitivity(imageIndex) = ...
        TP / ...
        (TP + FN + eps);

    %% Specificity

    baselineSpecificity(imageIndex) = ...
        TN / ...
        (TN + FP + eps);

    %% Precision

    baselinePrecision(imageIndex) = ...
        TP / ...
        (TP + FP + eps);

    %% MCC

    denominator = sqrt( ...
        (TP+FP) * ...
        (TP+FN) * ...
        (TN+FP) * ...
        (TN+FN));

    if denominator == 0

        baselineMCC(imageIndex) = 0;

    else

        baselineMCC(imageIndex) = ...
            ((TP*TN)-(FP*FN)) / ...
            denominator;

    end

    %% =====================================================
    % PROPOSED METRICS
    % ======================================================

    TP = sum( ...
        proposed(:) & groundTruth(:));

    TN = sum( ...
        ~proposed(:) & ~groundTruth(:));

    FP = sum( ...
        proposed(:) & ~groundTruth(:));

    FN = sum( ...
        ~proposed(:) & groundTruth(:));

    %% Dice

    proposedDice(imageIndex) = ...
        2*TP / ...
        (2*TP + FP + FN + eps);

    %% Sensitivity

    proposedSensitivity(imageIndex) = ...
        TP / ...
        (TP + FN + eps);

    %% Specificity

    proposedSpecificity(imageIndex) = ...
        TN / ...
        (TN + FP + eps);

    %% Precision

    proposedPrecision(imageIndex) = ...
        TP / ...
        (TP + FP + eps);

    %% MCC

    denominator = sqrt( ...
        (TP+FP) * ...
        (TP+FN) * ...
        (TN+FP) * ...
        (TN+FN));

    if denominator == 0

        proposedMCC(imageIndex) = 0;

    else

        proposedMCC(imageIndex) = ...
            ((TP*TN)-(FP*FN)) / ...
            denominator;

    end

    fprintf( ...
        'Baseline Dice = %.4f | Proposed Dice = %.4f\n', ...
        baselineDice(imageIndex), ...
        proposedDice(imageIndex));

end

%% =========================================================
% MEAN AND STANDARD DEVIATION
% ==========================================================

meanBaselineDice = mean(baselineDice);
stdBaselineDice = std(baselineDice);

meanBaselineSensitivity = ...
    mean(baselineSensitivity);

stdBaselineSensitivity = ...
    std(baselineSensitivity);

meanBaselineSpecificity = ...
    mean(baselineSpecificity);

stdBaselineSpecificity = ...
    std(baselineSpecificity);

meanBaselinePrecision = ...
    mean(baselinePrecision);

stdBaselinePrecision = ...
    std(baselinePrecision);

meanBaselineMCC = ...
    mean(baselineMCC);

stdBaselineMCC = ...
    std(baselineMCC);


meanProposedDice = mean(proposedDice);
stdProposedDice = std(proposedDice);

meanProposedSensitivity = ...
    mean(proposedSensitivity);

stdProposedSensitivity = ...
    std(proposedSensitivity);

meanProposedSpecificity = ...
    mean(proposedSpecificity);

stdProposedSpecificity = ...
    std(proposedSpecificity);

meanProposedPrecision = ...
    mean(proposedPrecision);

stdProposedPrecision = ...
    std(proposedPrecision);

meanProposedMCC = ...
    mean(proposedMCC);

stdProposedMCC = ...
    std(proposedMCC);

%% =========================================================
% RESULTS TABLE
% ==========================================================

Method = {
    'Baseline Otsu'
    'Proposed Optimized Threshold'
    };

MeanDice = [
    meanBaselineDice
    meanProposedDice
    ];

StdDice = [
    stdBaselineDice
    stdProposedDice
    ];

MeanSensitivity = [
    meanBaselineSensitivity
    meanProposedSensitivity
    ];

MeanSpecificity = [
    meanBaselineSpecificity
    meanProposedSpecificity
    ];

MeanPrecision = [
    meanBaselinePrecision
    meanProposedPrecision
    ];

MeanMCC = [
    meanBaselineMCC
    meanProposedMCC
    ];

ResultsTable = table( ...
    Method, ...
    MeanDice, ...
    StdDice, ...
    MeanSensitivity, ...
    MeanSpecificity, ...
    MeanPrecision, ...
    MeanMCC);

%% =========================================================
% DISPLAY RESULTS
% ==========================================================

fprintf('\n\n');
fprintf('====================================================\n');
fprintf('          TRAINING SET COMPARISON\n');
fprintf('====================================================\n\n');

disp(ResultsTable);

%% =========================================================
% IMPROVEMENT
% ==========================================================

diceImprovement = ...
    meanProposedDice - meanBaselineDice;

fprintf('\n====================================================\n');
fprintf('                  IMPROVEMENT\n');
fprintf('====================================================\n');

fprintf('\nBaseline Dice : %.4f\n', ...
    meanBaselineDice);

fprintf('Proposed Dice : %.4f\n', ...
    meanProposedDice);

fprintf('Difference    : %.4f\n', ...
    diceImprovement);

fprintf('Percentage improvement: %.2f%%\n', ...
    100*diceImprovement / ...
    (meanBaselineDice + eps));

%% =========================================================
% VISUALIZE COMPARISON
% ==========================================================

figure( ...
    'Name', ...
    'Baseline vs Proposed', ...
    'NumberTitle', ...
    'off');

metrics = [
    meanBaselineDice
    meanProposedDice
    ];

bar(metrics);

grid on;

ylabel('Mean Dice');

title( ...
    'Baseline vs Proposed Method');

xticklabels({ ...
    'Baseline Otsu', ...
    'Proposed Optimized'});

%% =========================================================
% SAVE
% ==========================================================

save( ...
    fullfile( ...
    projectFolder, ...
    'results', ...
    'phase10_training_comparison.mat'), ...
    'ResultsTable', ...
    'baselineDice', ...
    'proposedDice', ...
    'baselineSensitivity', ...
    'proposedSensitivity', ...
    'baselineSpecificity', ...
    'proposedSpecificity', ...
    'baselinePrecision', ...
    'proposedPrecision', ...
    'baselineMCC', ...
    'proposedMCC', ...
    'bestFactor', ...
    'diceImprovement');

fprintf('\nResults saved successfully.\n');

fprintf('\n====================================================\n');
fprintf('PHASE 10 COMPLETED\n');
fprintf('====================================================\n');