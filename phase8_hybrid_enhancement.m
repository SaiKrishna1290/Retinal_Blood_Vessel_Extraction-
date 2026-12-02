clc;
clear;
close all;

%% =========================================================
% RETINAL BLOOD VESSEL DETECTION
% PHASE 8 - HYBRID VESSEL ENHANCEMENT
%
% Proposed idea:
%
% Matched Filter Response
%          +
% Hessian Vesselness
%          ↓
%       Fusion
%          ↓
% Hybrid Vessel Response
%
% =========================================================

%% =========================================================
% PROJECT PATH
% ==========================================================

codeFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(codeFolder);

imageFolder = fullfile(projectFolder, ...
    'dataset', 'archive', ...
    'drive-train', 'training', 'images');

maskFolder = fullfile(projectFolder, ...
    'dataset', 'archive', ...
    'drive-train', 'training', 'mask');

%% =========================================================
% LOAD IMAGE
% ==========================================================

imageFiles = dir(fullfile(imageFolder, '*.tif'));
maskFiles = dir(fullfile(maskFolder, '*.gif'));

imageIndex = 1;

filename = fullfile( ...
    imageFiles(imageIndex).folder, ...
    imageFiles(imageIndex).name);

img = im2double(imread(filename));

%% =========================================================
% GREEN CHANNEL + CLAHE
% ==========================================================

greenChannel = img(:,:,2);

enhancedImage = adapthisteq(greenChannel);

%% =========================================================
% PART A
% MULTI-SCALE MATCHED FILTER
% ==========================================================

scales = [1 2 3];

angles = 0:15:165;

matchedResponse = zeros(size(enhancedImage));

fprintf('\n============================================\n');
fprintf('PART A: MATCHED FILTER\n');
fprintf('============================================\n');

for s = 1:length(scales)

    sigma = scales(s);

    L = ceil(4*sigma);

    [X,Y] = meshgrid(-L:L, -L:L);

    kernel = -exp(-(X.^2)/(2*sigma^2));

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

%% =========================================================
% PART B
% HESSIAN-BASED VESSELNESS
% ==========================================================

fprintf('\n============================================\n');
fprintf('PART B: HESSIAN VESSELNESS\n');
fprintf('============================================\n');

hessianResponse = zeros(size(enhancedImage));

%% Use multiple scales

hessianScales = [1 2 3];

for s = 1:length(hessianScales)

    sigma = hessianScales(s);

    %% Gaussian smoothing

    smoothed = imgaussfilt( ...
        enhancedImage, sigma);

    %% First derivative gradients

    [Ix, Iy] = gradient(smoothed);

    %% Second derivatives

    [Ixx, Ixy] = gradient(Ix);

    [~, Iyy] = gradient(Iy);

    %% Hessian eigenvalues

    traceH = Ixx + Iyy;

    determinantH = ...
        Ixx .* Iyy - Ixy.^2;

    discriminant = ...
        sqrt(max(traceH.^2 - ...
        4*determinantH, 0));

    lambda1 = ...
        (traceH + discriminant)/2;

    lambda2 = ...
        (traceH - discriminant)/2;

    %% Arrange eigenvalues by magnitude

    absLambda1 = abs(lambda1);
    absLambda2 = abs(lambda2);

    swapIndex = absLambda1 > absLambda2;

    temp = lambda1(swapIndex);

    lambda1(swapIndex) = ...
        lambda2(swapIndex);

    lambda2(swapIndex) = temp;

    %% Vesselness condition
    %
    % Retinal vessels are darker than surroundings,
    % therefore we focus on negative curvature.

    vesselMask = lambda2 < 0;

    %% Ratio of eigenvalues

    Rb = abs(lambda1) ./ ...
        (abs(lambda2) + eps);

    %% Vesselness response

    beta = 0.5;

    vesselness = exp( ...
        -(Rb.^2)/(2*beta^2));

    %% Suppress non-vessel structures

    vesselness(~vesselMask) = 0;

    %% Normalize each scale

    vesselness = mat2gray(vesselness);

    %% Keep maximum response across scales

    hessianResponse = max( ...
        hessianResponse, ...
        vesselness);

end

hessianResponse = mat2gray(hessianResponse);

%% =========================================================
% PART C
% HYBRID FUSION
% ==========================================================

alpha = 0.5;

hybridResponse = ...
    alpha * matchedResponse + ...
    (1-alpha) * hessianResponse;

hybridResponse = mat2gray(hybridResponse);

%% =========================================================
% FOV MASK
% ==========================================================

fovMask = imread(fullfile( ...
    maskFiles(imageIndex).folder, ...
    maskFiles(imageIndex).name));

fovMask = fovMask > 0;

matchedResponse(~fovMask) = 0;
hessianResponse(~fovMask) = 0;
hybridResponse(~fovMask) = 0;

%% =========================================================
% DISPLAY
% ==========================================================

figure( ...
    'Name','Phase 8 - Hybrid Vessel Enhancement', ...
    'NumberTitle','off');

subplot(2,3,1);

imshow(img);

title('Original Retinal Image');

subplot(2,3,2);

imshow(greenChannel);

title('Green Channel');

subplot(2,3,3);

imshow(enhancedImage);

title('CLAHE');

subplot(2,3,4);

imshow(matchedResponse);

title('Matched Filter');

subplot(2,3,5);

imshow(hessianResponse);

title('Hessian Vesselness');

subplot(2,3,6);

imshow(hybridResponse);

title('Hybrid Response');

%% =========================================================
% DISPLAY HYBRID IMAGE
% ==========================================================

figure( ...
    'Name','Proposed Hybrid Vessel Response', ...
    'NumberTitle','off');

imshow(hybridResponse);

title('Proposed Hybrid Vessel Enhancement');

%% =========================================================
% INFORMATION
% ==========================================================

fprintf('\n============================================\n');
fprintf('HYBRID METHOD INFORMATION\n');
fprintf('============================================\n');

fprintf('Matched filter weight : %.2f\n', alpha);

fprintf('Hessian weight        : %.2f\n', ...
    1-alpha);

fprintf('Matched scales        : ');

fprintf('%.1f ', scales);

fprintf('\n');

fprintf('Hessian scales        : ');

fprintf('%.1f ', hessianScales);

fprintf('\n');

fprintf('\nHybrid vessel enhancement completed.\n');

fprintf('============================================\n');
fprintf('PHASE 8 COMPLETED\n');
fprintf('============================================\n');

%% =========================================================
% SAVE
% ==========================================================

save(fullfile(projectFolder, ...
    'results', ...
    'phase8_hybrid_results.mat'), ...
    'matchedResponse', ...
    'hessianResponse', ...
    'hybridResponse', ...
    'fovMask', ...
    'alpha');

fprintf('\nPhase 8 results saved successfully.\n');