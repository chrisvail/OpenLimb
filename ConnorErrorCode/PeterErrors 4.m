%% A script to measure error/fit between to triangulated mesh structures
% Connor Myant
% 27/03/26

% 1. Both meshes must be in close correspondence and error free.
% 2. First we check the areas of the meshes are similar and reduce the size of
% the largest mesh based on a nearest neighbour search of the
% small-to-large mesh.
% 3. Then we check meshes have similar vertex densities, we want a minimium
% ratio of ??. we can increase vertex density on the sparse mesh using
% subdivision which does not alter the meshes morphology.
% 4. measure error in 4 steps; point-2-point and point-2-mesh both forward
% and backwards (Ground truth to query mesh, visa-versa).

%% initialise
close all; clear all; clc; warning('off', 'all');

%% define file locations
ScanPath = 'C:\Users\cwm06\OneDrive - Imperial College London\Work Files\Rigs and projects\Petter Insoles\Matlab'; % Adapt to your own path
groundTruthLocation = 'C:\Users\cwm06\OneDrive - Imperial College London\Work Files\Rigs and projects\Petter Insoles\Matlab\Ground truth\Body1.stl';

%% Setup Results Table
VarNames = {'File_Name','Number of Vertices','VertexRatio','Number of faces','mean TRI area','Total MESH area','Area Ratio',...
    'MaxPeak_Comp_P2P', 'MaxPeak_Comp_P2M', 'MaxPeak_GT_P2P', 'MaxPeak_GT_P2M', 'Av_MaxP',...
    'MaxValley_Comp_P2P', 'MaxValley_Comp_P2M', 'MaxValley_GT_P2P', 'MaxValley_GT_P2M', 'Av_MaxV',...
    'MaxHeight_Comp_P2P', 'MaxHeight_Comp_P2M', 'MaxHeight_GT_P2P', 'MaxHeight_GT_P2M', 'Av_MaxH',...
    'Mean_Comp_P2P', 'Mean_Comp_P2M', 'Mean_GT_P2P', 'Mean_GT_P2M', 'Av_mean',...
    'RSME_Comp_P2P', 'RSME_Comp_P2M','RSME_GT_P2P', 'RSME_GT_P2M', 'Av_RSME',...
    'Skew_Comp_P2P', 'Skew_Comp_P2M', 'Skew_GT_P2P', 'Skew_GT_P2M', 'Av_Skew',...
    'Kurtosis_Comp_P2P', 'Kurtosis_Comp_P2M', 'Kurtosis_GT_P2P', 'Kurtosis_GT_P2M', 'Av_Kurt'};


VarTypes = {'cellstr','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double','double'};

Results_Table = table('Size', [0 length(VarNames)],'VariableNames', VarNames, 'VariableTypes', VarTypes);

%% create list of 'scans' folder contents
listing = dir(ScanPath);
listing ([listing.isdir] == 0) = []; %remove unwanted files
listing = listing(~ismember({listing(:).name},{'.','..'}));
listing = listing(~startsWith({listing.name}, '._'));

%% Load ground truth
GroundTruthMesh = readSurfaceMesh(groundTruthLocation);

TR_GT = triangulation(double(GroundTruthMesh.Faces),GroundTruthMesh.Vertices);
[GTmeanArea,GTtotalArea] = stlVolume(GroundTruthMesh.Vertices',GroundTruthMesh.Faces');

% Update results table with ground truth properties
Results_Table = [Results_Table;{'Ground Truth',GroundTruthMesh.NumVertices, nan, GroundTruthMesh.NumFaces,GTmeanArea,GTtotalArea,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan,nan}];

%% main Loop
for outerloop=1:size(listing,1) %how many sub folders/meshes there are in 'scans' folder
    
    FolderName = listing(outerloop).name;
    listing2 = dir(fullfile(listing(outerloop).folder,listing(outerloop).name));
    listing2 ([listing2.isdir] == 1) = []; %remove unwanted files
    listing2 = listing2(~ismember({listing2(:).name},{'.','..'}));
    listing2 = listing2(~startsWith({listing2.name}, '._'));
    
    if ~contains(listing(outerloop).name,'Ground truth')
        %% Load in the mesh
        for innerloop = 1:size(listing2,1) %how many files there are in each sub folder
            
            PathName = listing2(innerloop).folder;
            FileName = listing2(innerloop).name;
            
            if contains(FileName,'.stl','IgnoreCase',true) %we only care about folders that contain a properly aligned mesh file
                ComparisonMesh = readSurfaceMesh(fullfile(PathName, FileName));
                
                VertexRatio = 0;
                loop =1;
                while VertexRatio <=4
                    TR_Comp = triangulation(double(ComparisonMesh.Faces), ComparisonMesh.Vertices);
                    
                    % first check areas are similar
                    [~,totalArea] = stlVolume(ComparisonMesh.Vertices',ComparisonMesh.Faces');
                    AreaRatio = GTtotalArea/totalArea;
                    
                    %compare surface area of meshes to see if there is a significant difference
                    % if AreaRatio>1.1 % input mesh is a lot smaller than GT
                    %     % find the boundary points on the input mesh
                    %     [~, Pfit] = freeBoundary(TR_Comp);
                    %     [tf, ~] = ismember(TR_Comp.Points,Pfit,'rows');
                    %     [Boundary_PointsOfInputMesh, ~] = find(tf);
                    %
                    %     % crop GT by all vertices that find a boundary
                    %     % point on input mesh as closest point
                    %     [IDS, ~] = knnsearch(TR_Comp.Points,TR_GT.Points); %finds the nearest neighbor in GT mesh for each point in query mesh
                    %     % find points that matched with a boundary point of fitted
                    %     [tf, ~] = ismember(IDS,Boundary_PointsOfInputMesh);
                    %     vertices2remove = find(tf);
                    %     [~, faceidx] = ismember(TR_GT.ConnectivityList, vertices2remove);
                    %     faces2keep = all(faceidx == 0, 2);              % faces with no NaN vertices
                    %     kept_faces = TR_GT.ConnectivityList(faces2keep, :);
                    %
                    %     % Build compact mesh (first reindexing)
                    %     [vinds, ~, indn] = unique(kept_faces);
                    %     faces    = reshape(indn, [], 3);                % faces in local indexing
                    %     vertices = TR_GT.Points(vinds, :);                 % local vertices
                    %
                    %     TR_GT = triangulation(faces,vertices);
                    %     % now we should have a GT mesh of similar size to the input mesh
                    %
                    %     %remove islands etc
                    %     [TR_GT, GroundTruthMesh] = RemoveIslands(TR_GT);
                    %
                    %     % check surface areas ratio
                    %     [GTmeanArea,GTtotalArea] = stlVolume(GroundTruthMesh.Vertices',GroundTruthMesh.Faces');
                    %     AreaRatio = GTtotalArea/totalArea;
                    %
                    % elseif AreaRatio<0.9 %input mesh is a lot larger than GT
                    %     % find the boundary points on the GT mesh
                    %     [~, Pfit] = freeBoundary(TR_GT);
                    %     [tf, ~] = ismember(TR_GT.Points,Pfit,'rows');
                    %     [Boundary_PointsOfGTMesh, ~] = find(tf);
                    %
                    %     % crop GT by all vertices that find a boundary
                    %     % point on input mesh as closest point
                    %     [IDS, ~] = knnsearch(TR_GT.Points,TR_Comp.Points); %finds the nearest neighbor in GT mesh for each point in query mesh
                    %     % find points that matched with a boundary point of fitted
                    %     [tf, ~] = ismember(IDS,Boundary_PointsOfGTMesh);
                    %     vertices2remove = find(tf);
                    %     [~, faceidx] = ismember(TR_Comp.ConnectivityList, vertices2remove);
                    %     faces2keep = all(faceidx == 0, 2);              % faces with no NaN vertices
                    %     kept_faces = TR_Comp.ConnectivityList(faces2keep, :);
                    %
                    %     % Build compact mesh (first reindexing)
                    %     [vinds, ~, indn] = unique(kept_faces);
                    %     faces    = reshape(indn, [], 3);                % faces in local indexing
                    %     vertices = TR_Comp.Points(vinds, :);                 % local vertices
                    %
                    %     TR_Comp = triangulation(faces,vertices);
                    %     % now we should have a GT mesh of similar size to the input mesh
                    %
                    %     %remove islands etc
                    %     [TR_Comp, ComparisonMesh] = RemoveIslands(TR_Comp);
                    %
                    %     % check surface areas ratio
                    %     [meanArea,totalArea] = stlVolume(ComparisonMesh.Vertices',ComparisonMesh.Faces');
                    %     AreaRatio = GTtotalArea/totalArea;
                    %
                    % end
                    
                    %% now check vertex ratios
                    VertexRatio = double(ComparisonMesh.NumVertices)/double(GroundTruthMesh.NumVertices);
                    
                    % if VertexRatio < 0.1
                    %     while VertexRatio<0.1
                    %         subdivide(ComparisonMesh,"midpoint-split",1);
                    %         VertexRatio = double(ComparisonMesh.NumVertices)/double(GroundTruthMesh.NumVertices);
                    %     end
                    %     TR_Comp = triangulation(double(ComparisonMesh.Faces), ComparisonMesh.Vertices);
                    % elseif VertexRatio > 2
                    %     while VertexRatio>2
                    %         subdivide(GroundTruthMesh,"midpoint-split",1);
                    %         VertexRatio = double(ComparisonMesh.NumVertices)/double(GroundTruthMesh.NumVertices);
                    %     end
                    %     TR_GT = triangulation(double(GroundTruthMesh.Faces), GroundTruthMesh.Vertices);
                    % end
                    
                    
                    %%  cal forward H-dist from query mesh to ground truth - point to point
                    [idx, d_unsigned] = knnsearch(TR_GT.Points,TR_Comp.Points); %finds the nearest neighbor in orig mesh for each point in query mesh
                    
                    % We now want to convert our distance (mag) measurement
                    % into a signed distance measurement
                    nearestPoints = TR_GT.Points(idx, :);    % matched points
                    diff = TR_Comp.Points - nearestPoints;     % vector differences
                    
                    P = TR_GT.Points;
                    F = TR_GT.ConnectivityList;
                    
                    v1 = P(F(:,2), :) - P(F(:,1), :);
                    v2 = P(F(:,3), :) - P(F(:,1), :);
                    faceNormals = cross(v1, v2, 2);
                    faceNormals = faceNormals ./ vecnorm(faceNormals, 2, 2);
                    
                    numVerts = size(P,1);
                    vertexFaces = cell(numVerts,1);
                    for f = 1:size(F,1)
                        vertexFaces{F(f,1)}(end+1) = f;
                        vertexFaces{F(f,2)}(end+1) = f;
                        vertexFaces{F(f,3)}(end+1) = f;
                    end
                    
                    chosenNormals = zeros(size(diff));
                    for i = 1:size(diff,1)
                        attachedFaces = vertexFaces{idx(i)};
                        if isempty(attachedFaces) || norm(diff(i,:)) == 0
                            continue
                        end
                        
                        di_unit = diff(i,:) / norm(diff(i,:));
                        candidateNormals = faceNormals(attachedFaces,:);
                        scores = candidateNormals * di_unit.';
                        [~, k] = max(abs(scores));
                        chosenNormals(i,:) = candidateNormals(k,:);
                    end
                    
                    sgn = sign(sum(diff .* chosenNormals, 2));
                    sgn(sgn == 0) = 1;
                    
                    dist_CompPP = (sgn*-1) .* d_unsigned;
                    
                    % remove outliers. This helps to ignore any small errors or artifacts in the input mesh.
                    if kurtosis(dist_CompPP,0)>3 || kurtosis(dist_CompPP,0)<-3
                        [~, Tfrm] = rmoutliers(dist_CompPP,'quartiles'); %outliers are defined as elements more than 1.5 interquartile ranges above the upper quartile (75 percent) or below the lower quartile (25 percent).
                        dist_CompPP(Tfrm) = nan;
                    end
                    
                    MaxPeak_Comp_P2P = abs(max(dist_CompPP, [], 'omitnan')); % Sp, Maximum peak height
                    MaxValley_Comp_P2P = abs(min(dist_CompPP, [], 'omitnan')); %Sv, maximum valley
                    MaxHeight_Comp_P2P = MaxPeak_Comp_P2P + MaxValley_Comp_P2P; % Sz, Maximum Height
                    Mean_Comp_P2P = mean(abs(dist_CompPP), 'omitnan'); %Sa, average error
                    RMSE_Comp_P2P = sqrt(mean(dist_CompPP.^2, 'omitnan')); %rms
                    Skew_Comp_P2P = skewness(dist_CompPP,0); % Sk, unbiased skewness. a measure of peaks of valley domination
                    Kurtosis_Comp_P2P = kurtosis(dist_CompPP,0); % K, kurtosis, a measure of how outlier prone it is. noise.
                    
                    %% cal forward H-dist from query mesh to ground truth - point to mesh
                    %set up ray trace
                    Normals_Comp = vertexNormal(TR_Comp);
                    normals_count = 1:size(Normals_Comp,1);
                    Points = TR_Comp.Points;
                    Options.DirectionOrEnd = 'Direction';
                    Options.SingleDouble = 'Double';
                    Options.FacetSided = 'two';
                    Options.FirstLastInside = 'All';
                    
                    meshStructure = RayTriangle_Precompute(TR_GT);
                    meshStructure = RayTriangle_BuildGrid(meshStructure);
                    
                    [Intersection, ~, ~] = arrayfun(@(x) RayTriangle_Intersection_Grid (meshStructure, Points(x,:), Normals_Comp(x,:), Options), normals_count, 'UniformOutput', false);
                    
                    %checks for multiple intersections (then takes the shortest distance)
                    for i = 1:numel(Intersection)
                        if ~isempty(Intersection{i}) && size(Intersection{i},1) > 1
                            O   = Points(i,:);
                            pts = Intersection{i};
                            [~, idxMin] = min(sqrt(sum((pts - O).^2, 2)));
                            Intersection{i} = pts(idxMin,:);
                        end
                    end
                    
                    % check for empty cells (no intersections)
                    emptyIdx = cellfun(@isempty, Intersection);  % Replace empty with NaN(1,3)
                    Intersection(emptyIdx) = {[nan nan nan]};
                    
                    Intersection_mat = vertcat(Intersection{:}); % Concatenate
                    
                    d_unsigned = vecnorm(Intersection_mat-Points,2,2); %unsigned euclidean distance magnitude
                    
                    diff = TR_Comp.Points - Intersection_mat;     % vector differences
                    
                    P = TR_GT.Points;
                    F = TR_GT.ConnectivityList;
                    
                    v1 = P(F(:,2), :) - P(F(:,1), :);
                    v2 = P(F(:,3), :) - P(F(:,1), :);
                    faceNormals = cross(v1, v2, 2);
                    faceNormals = faceNormals ./ vecnorm(faceNormals, 2, 2);
                    
                    numVerts = size(P,1);
                    vertexFaces = cell(numVerts,1);
                    for f = 1:size(F,1)
                        vertexFaces{F(f,1)}(end+1) = f;
                        vertexFaces{F(f,2)}(end+1) = f;
                        vertexFaces{F(f,3)}(end+1) = f;
                    end
                    
                    chosenNormals = zeros(size(diff));
                    for i = 1:size(diff,1)
                        attachedFaces = vertexFaces{idx(i)};
                        if isempty(attachedFaces) || norm(diff(i,:)) == 0
                            continue
                        end
                        
                        di_unit = diff(i,:) / norm(diff(i,:));
                        candidateNormals = faceNormals(attachedFaces,:);
                        scores = candidateNormals * di_unit.';
                        [~, k] = max(abs(scores));
                        chosenNormals(i,:) = candidateNormals(k,:);
                    end
                    
                    sgn = sign(sum(diff .* chosenNormals, 2));
                    sgn(sgn == 0) = 1;
                    
                    dist_CompP2M = (sgn*-1) .* d_unsigned;
                    
                    %remove outliers. This helps to ignore any small errors or artifacts in the input mesh.
                    if kurtosis(dist_CompP2M,0)>3 || kurtosis(dist_CompP2M,0)<-3
                        [~, Tfrm] = rmoutliers(dist_CompP2M,'quartiles'); %outliers are defined as elements more than 1.5 interquartile ranges above the upper quartile (75 percent) or below the lower quartile (25 percent).
                        dist_CompP2M(Tfrm) = nan;
                    end
                    
                    MaxPeak_Comp_P2M = abs(max(dist_CompP2M, [], 'omitnan')); % Sp, Maximum peak height
                    MaxValley_Comp_P2M = abs(min(dist_CompP2M, [], 'omitnan')); %Sv, maximum valley
                    MaxHeight_Comp_P2M = MaxPeak_Comp_P2M + MaxValley_Comp_P2M; % Sz, Maximum Height
                    Mean_Comp_P2M = mean(abs(dist_CompP2M), 'omitnan'); %Sa, average error
                    RMSE_Comp_P2M = sqrt(mean(dist_CompP2M.^2, 'omitnan')); %rms
                    Skew_Comp_P2M = skewness(dist_CompP2M,0); % Sk, unbiased skewness. a measure of peaks of valley domination
                    Kurtosis_Comp_P2M = kurtosis(dist_CompP2M,0); % K, kurtosis, a measure of how outlier prone it is. noise.
                    
                    %% cal backward H-dist from ground truth to query mesh - point 2 point
                    [idx, d_unsigned] = knnsearch(TR_Comp.Points,TR_GT.Points); %finds the nearest neighbor in orig mesh for each point in query mesh
                    
                    % We now want to convert our distance (mag) measurement
                    % into a signed distance measurement
                    nearestPoints = TR_Comp.Points(idx, :);    % matched points
                    diff = TR_GT.Points - nearestPoints;     % vector differences
                    
                    P = TR_Comp.Points;
                    F = TR_Comp.ConnectivityList;
                    
                    v1 = P(F(:,2), :) - P(F(:,1), :);
                    v2 = P(F(:,3), :) - P(F(:,1), :);
                    faceNormals = cross(v1, v2, 2);
                    faceNormals = faceNormals ./ vecnorm(faceNormals, 2, 2);
                    
                    numVerts = size(P,1);
                    vertexFaces = cell(numVerts,1);
                    for f = 1:size(F,1)
                        vertexFaces{F(f,1)}(end+1) = f;
                        vertexFaces{F(f,2)}(end+1) = f;
                        vertexFaces{F(f,3)}(end+1) = f;
                    end
                    
                    chosenNormals = zeros(size(diff));
                    for i = 1:size(diff,1)
                        attachedFaces = vertexFaces{idx(i)};
                        if isempty(attachedFaces) || norm(diff(i,:)) == 0
                            continue
                        end
                        
                        di_unit = diff(i,:) / norm(diff(i,:));
                        candidateNormals = faceNormals(attachedFaces,:);
                        scores = candidateNormals * di_unit.';
                        [~, k] = max(abs(scores));
                        chosenNormals(i,:) = candidateNormals(k,:);
                    end
                    
                    sgn = sign(sum(diff .* chosenNormals, 2));
                    sgn(sgn == 0) = 1;
                    
                    dist_GTPP = sgn .* d_unsigned;
                    
                    % remove outliers
                    if kurtosis(dist_GTPP,0)>3 || kurtosis(dist_GTPP,0)<-3
                        [~, Tfrm] = rmoutliers(dist_GTPP,'quartiles'); %outliers are defined as elements more than 1.5 interquartile ranges above the upper quartile (75 percent) or below the lower quartile (25 percent).
                        dist_GTPP(Tfrm) = nan;
                    end
                    
                    MaxPeak_GT_P2P = abs(max(dist_GTPP, [], 'omitnan')); % Sp, Maximum peak height
                    MaxValley_GT_P2P = abs(min(dist_GTPP, [], 'omitnan')); %Sv, maximum valley
                    MaxHeight_GT_P2P = MaxPeak_GT_P2P + MaxValley_GT_P2P; % Sz, Maximum Height
                    Mean_GT_P2P = mean(abs(dist_GTPP), 'omitnan'); %Sa, average error
                    RMSE_GT_P2P = sqrt(mean(dist_GTPP.^2, 'omitnan')); %rms
                    Skew_GT_P2P = skewness(dist_GTPP,0); % Sk, unbiased skewness. a measure of peaks of valley domination
                    Kurtosis_GT_P2P = kurtosis(dist_GTPP,0); % K, kurtosis, a measure of how outlier prone it is. noise.
                    
                    %% cal backward H-dist from ground truth to query mesh - point 2 mesh
                    Normals_GT = vertexNormal(TR_GT);
                    normals_count = 1:size(Normals_GT,1);
                    Points = TR_GT.Points;
                    
                    meshStructure = RayTriangle_Precompute(TR_Comp);
                    meshStructure = RayTriangle_BuildGrid(meshStructure);
                    
                    [Intersection, ~, ~] = arrayfun(@(x) RayTriangle_Intersection_Grid (meshStructure, Points(x,:), Normals_GT(x,:), Options), normals_count, 'UniformOutput', false);
                    
                    %checks for multiple intersections (then takes the shortest distance)
                    for i = 1:numel(Intersection)
                        if ~isempty(Intersection{i}) && size(Intersection{i},1) > 1
                            O   = Points(i,:);
                            pts = Intersection{i};
                            [~, idxMin] = min(sum((pts - O).^2, 2));
                            Intersection{i} = pts(idxMin,:);
                        end
                    end
                    
                    % check for empty cells (no intersections)
                    emptyIdx = cellfun(@isempty, Intersection);  % Replace empty with NaN(1,3)
                    Intersection(emptyIdx) = {[nan nan nan]};
                    Intersection_mat = vertcat(Intersection{:}); % Concatenate
                    
                    d_unsigned = vecnorm(Intersection_mat-Points,2,2); %unsigned distance magnitude
                    
                    diff = TR_GT.Points - Intersection_mat;     % vector differences
                    
                    P = TR_Comp.Points;
                    F = TR_Comp.ConnectivityList;
                    
                    v1 = P(F(:,2), :) - P(F(:,1), :);
                    v2 = P(F(:,3), :) - P(F(:,1), :);
                    faceNormals = cross(v1, v2, 2);
                    faceNormals = faceNormals ./ vecnorm(faceNormals, 2, 2);
                    
                    numVerts = size(P,1);
                    vertexFaces = cell(numVerts,1);
                    for f = 1:size(F,1)
                        vertexFaces{F(f,1)}(end+1) = f;
                        vertexFaces{F(f,2)}(end+1) = f;
                        vertexFaces{F(f,3)}(end+1) = f;
                    end
                    
                    chosenNormals = zeros(size(diff));
                    for i = 1:size(diff,1)
                        attachedFaces = vertexFaces{idx(i)};
                        if isempty(attachedFaces) || norm(diff(i,:)) == 0
                            continue
                        end
                        
                        di_unit = diff(i,:) / norm(diff(i,:));
                        candidateNormals = faceNormals(attachedFaces,:);
                        scores = candidateNormals * di_unit.';
                        [~, k] = max(abs(scores));
                        chosenNormals(i,:) = candidateNormals(k,:);
                    end
                    
                    sgn = sign(sum(diff .* chosenNormals, 2));
                    sgn(sgn == 0) = 1;
                    
                    dist_GTP2M = (sgn) .* d_unsigned;
                    
                    %remove outliers
                    if kurtosis(dist_GTP2M,0)>3 || kurtosis(dist_GTP2M,0)<-3
                        [~, Tfrm] = rmoutliers(dist_GTP2M,'quartiles'); %outliers are defined as elements more than 1.5 interquartile ranges above the upper quartile (75 percent) or below the lower quartile (25 percent).
                        dist_GTP2M(Tfrm) = nan;
                    end
                    
                    MaxPeak_GT_P2M = abs(max(dist_GTP2M, [], 'omitnan')); % Sp, Maximum peak height
                    MaxValley_GT_P2M = abs(min(dist_GTP2M, [], 'omitnan')); %Sv, maximum valley
                    MaxHeight_GT_P2M =  MaxPeak_GT_P2M + MaxValley_GT_P2M; % Sz, Maximum Height
                    Mean_GT_P2M = mean(abs(dist_GTP2M), 'omitnan'); %Sa, average error
                    RMSE_GT_P2M = sqrt(mean(dist_GTP2M.^2, 'omitnan')); %rms
                    Skew_GT_P2M = skewness(dist_GTP2M,0); % Sk, unbiased skewness. a measure of peaks of valley domination
                    Kurtosis_GT_P2M = kurtosis(dist_GTP2M,0); % K, kurtosis, a measure of how outlier prone it is. noise.
                    
                    %% calculate final combined values
                    MaxP = [MaxPeak_Comp_P2P, MaxPeak_Comp_P2M, MaxPeak_GT_P2P, MaxPeak_GT_P2M];
                    Av_MaxP =  mean(MaxP);
                    
                    MaxV = [MaxValley_Comp_P2P, MaxValley_Comp_P2M, MaxValley_GT_P2P, MaxValley_GT_P2M];
                    Av_MaxV =  mean(MaxV);
                    
                    MaxH = [MaxHeight_Comp_P2P, MaxHeight_Comp_P2M, MaxHeight_GT_P2P, MaxHeight_GT_P2M];
                    Av_MaxH =  mean(MaxH);
                    
                    averageE = [Mean_Comp_P2P, Mean_Comp_P2M, Mean_GT_P2P, Mean_GT_P2M];
                    Av_mean =  mean(averageE);
                    
                    RMSE_Values = [RMSE_Comp_P2P, RMSE_Comp_P2M, RMSE_GT_P2P, RMSE_GT_P2M];
                    Av_RMSE =  mean(RMSE_Values);
                    
                    Skew = [Skew_Comp_P2P, Skew_Comp_P2M, Skew_GT_P2P, Skew_GT_P2M];
                    Av_Skew =  mean(Skew);
                    
                    Kurt = [Kurtosis_Comp_P2P, Kurtosis_Comp_P2M, Kurtosis_GT_P2P, Kurtosis_GT_P2M];
                    Av_Kurt =  mean(Kurt);
                    
                    %% complete results table
                    Final = surfaceMesh(TR_Comp.Points,TR_Comp.ConnectivityList);
                    [meanArea,totalArea] = stlVolume(Final.Vertices',Final.Faces');
                    
                    Results_Table = [Results_Table;...
                        {listing(outerloop).name}, {ComparisonMesh.NumVertices}, {VertexRatio}, {ComparisonMesh.NumFaces}, {meanArea}, {totalArea}, {AreaRatio},...
                        {MaxPeak_Comp_P2P}, {MaxPeak_Comp_P2M}, {MaxPeak_GT_P2P}, {MaxPeak_GT_P2M}, {Av_MaxP},...
                        {MaxValley_Comp_P2P}, {MaxValley_Comp_P2M}, {MaxValley_GT_P2P}, {MaxValley_GT_P2M}, {Av_MaxV},...
                        {MaxHeight_Comp_P2P}, {MaxHeight_Comp_P2M}, {MaxHeight_GT_P2P}, {MaxHeight_GT_P2M}, {Av_MaxH},...
                        {Mean_Comp_P2P}, {Mean_Comp_P2M}, {Mean_GT_P2P}, {Mean_GT_P2M}, {Av_mean},...
                        {RMSE_Comp_P2P}, {RMSE_Comp_P2M}, {RMSE_GT_P2P}, {RMSE_GT_P2M}, {Av_RMSE},...
                        {Skew_Comp_P2P}, {Skew_Comp_P2M}, {Skew_GT_P2P}, {Skew_GT_P2M}, {Av_Skew},...
                        {Kurtosis_Comp_P2P}, {Kurtosis_Comp_P2M}, {Kurtosis_GT_P2M}, {Kurtosis_GT_P2P}, {Av_Kurt}];
                    
                    % % add all data to a store
                    % Data(outerloop).Mesh{loop} = Final;
                    % Data(outerloop).Name{loop} = listing(outerloop).name;
                    % Data(outerloop).dist_CompPP{loop} = dist_CompPP;
                    % Data(outerloop).dist_GTPP{loop} = dist_GTPP;
                    % Data(outerloop).dist_CompP2M{loop} = dist_CompP2M;
                    % Data(outerloop).dist_GTP2M{loop} = dist_GTP2M;
                    
                    
                    %% plots
                    % Comparison to Groundtruth Point-2-Point
                    fig = figure;
                    filename = [listing(outerloop).name ' to GT - P2P'];
                    title(filename)
                    % GTface=patch('Faces',TR_GT.ConnectivityList,'Vertices',TR_GT.Points,'FaceColor',"#d3d3d3",'EdgeColor','none','FaceAlpha',0.5);
                    % hold on
                    Pface=patch('Faces',TR_Comp.ConnectivityList,'Vertices',TR_Comp.Points);
                    Pface.FaceColor = 'flat';
                    Pface.EdgeColor = 'flat';
                    Pface.FaceVertexCData = dist_CompPP;
                    c = colorbar;
                    c.Location = 'eastoutside';
                    c.Label.String = 'Error (mm)';
                    xlim([-80 80])
                    ylim([-125 125])
                    clim([-2 2])
                    grid on
                    axis vis3d
                    savefig(filename)
                    close(fig)
                    
                    % Comparison to Groundtruth Point-2-mesh
                    fig = figure;
                    filename = [listing(outerloop).name ' to GT - P2M'];
                    title(filename)
                    % GTface=patch('Faces',TR_GT.ConnectivityList,'Vertices',TR_GT.Points,'FaceColor',"#d3d3d3",'EdgeColor','none','FaceAlpha',0.5);
                    % hold on
                    Pface=patch('Faces',TR_Comp.ConnectivityList,'Vertices',TR_Comp.Points);
                    Pface.FaceColor = 'flat';
                    Pface.EdgeColor = 'flat';
                    Pface.FaceVertexCData = dist_CompP2M;
                    c = colorbar;
                    c.Location = 'eastoutside';
                    c.Label.String = 'Error (mm)';
                    xlim([-80 80])
                    ylim([-125 125])
                    clim([-2 2])
                    grid on
                    axis vis3d
                    savefig(filename)
                    close(fig)
                    
                    % Ground truth to comparison point-2-point
                    fig = figure;
                    filename = ['Ground Truth to ' listing(outerloop).name ' - P2P'];
                    title(filename)
                    % Compface=patch('Faces',TR_Comp.ConnectivityList,'Vertices',TR_Comp.Points,'FaceColor',"#d3d3d3",'EdgeColor','none','FaceAlpha',0.5);
                    % hold on
                    Pface=patch('Faces',TR_GT.ConnectivityList,'Vertices',TR_GT.Points);
                    Pface.FaceColor = 'flat';
                    Pface.EdgeColor = 'flat';
                    Pface.FaceVertexCData = dist_GTPP;
                    c = colorbar;
                    c.Location = 'eastoutside';
                    c.Label.String = 'Error (mm)';
                    xlim([-80 80])
                    ylim([-125 125])
                    clim([-20 20])
                    grid on
                    axis vis3d
                    savefig(filename)
                    close(fig)
                    
                    % Ground truth to comparison point-2-mesh
                    fig = figure;
                    filename = ['Ground Truth to ' listing(outerloop).name ' - P2M'];
                    title(filename)
                    % Compface=patch('Faces',TR_Comp.ConnectivityList,'Vertices',TR_Comp.Points,'FaceColor',"#d3d3d3",'EdgeColor','none','FaceAlpha',0.5);
                    % hold on
                    Pface=patch('Faces',TR_GT.ConnectivityList,'Vertices',TR_GT.Points);
                    Pface.FaceColor = 'flat';
                    Pface.EdgeColor = 'flat';
                    Pface.FaceVertexCData = dist_GTP2M;
                    c = colorbar;
                    c.Location = 'eastoutside';
                    c.Label.String = 'Error (mm)';
                    xlim([-20 20])
                    ylim([-20 20])
                    clim([-0.1 0.1])
                    grid on
                    axis vis3d
                    savefig(filename)
                    close(fig)
                    
                    subdivide(ComparisonMesh,"midpoint-split",1);
                    loop = loop + 1;
                    % VertexRatio = double(ComparisonMesh.NumVertices)/double(GroundTruthMesh.NumVertices);
                end
            end
        end
    end
end

writetable(Results_Table,"Results_Test.xlsx"); %,'WriteMode','append');
% save('Data.m','Data')

function [meanArea,totalArea] = stlVolume(p,t)
    % Given a surface triangulation, compute the volume enclosed using
    % divergence theorem.
    % Assumption:Triangle nodes are ordered correctly, i.e.,computed normal is outwards
    % Input: p: (3xnPoints), t: (3xnTriangles)
    % Output: total volume enclosed, and total area of surface
    % Author: K. Suresh; suresh@engr.wisc.edu
    % Compute the vectors d13 and d12
    d13= [(p(1,t(2,:))-p(1,t(3,:))); (p(2,t(2,:))-p(2,t(3,:)));  (p(3,t(2,:))-p(3,t(3,:)))];
    d12= [(p(1,t(1,:))-p(1,t(2,:))); (p(2,t(1,:))-p(2,t(2,:))); (p(3,t(1,:))-p(3,t(2,:)))];
    cr = cross(d13,d12,1);%cross-product (vectorized)
    area = 0.5*sqrt(cr(1,:).^2+cr(2,:).^2+cr(3,:).^2);% Area of each triangle
    meanArea = mean(area)';
    totalArea = sum(area);
end


function mesh = RayTriangle_Precompute(TR)
    % Precompute per-face data for fast ray–triangle intersection.
    %
    % INPUT:
    %   TR : triangulation with fields:
    %        - Points
    %        - ConnectivityList
    %
    % OUTPUT:
    %   mesh : struct with precomputed data
    
    P = TR.Points;
    F = TR.ConnectivityList;
    
    v1 = P(F(:,1),:);
    v2 = P(F(:,2),:);
    v3 = P(F(:,3),:);
    
    % Per-face edges
    E1 = v2 - v1;
    E2 = v3 - v1;
    
    % Per-face AABBs
    minXYZ = min(cat(3, v1, v2, v3), [], 3);
    maxXYZ = max(cat(3, v1, v2, v3), [], 3);
    
    % Global bbox
    globalMin = min(minXYZ, [], 1);
    globalMax = max(maxXYZ, [], 1);
    
    mesh.TR        = TR;
    mesh.F         = F;
    mesh.v1        = v1;
    mesh.v2        = v2;
    mesh.v3        = v3;
    mesh.E1        = E1;
    mesh.E2        = E2;
    mesh.minXYZ    = minXYZ;
    mesh.maxXYZ    = maxXYZ;
    mesh.globalMin = globalMin;
    mesh.globalMax = globalMax;
    
    mesh.gridBuilt = false;     % flag set by RayTriangle_BuildGrid
end


function mesh = RayTriangle_BuildGrid(mesh, targetCellsPerDim)
    % Build a uniform 3D grid for spatial acceleration.
    %
    % INPUT:
    %   mesh : struct from RayTriangle_Precompute
    %   targetCellsPerDim : optional scalar; desired grid resolution per axis
    %                       (if omitted, chosen heuristically from #faces)
    %
    % OUTPUT:
    %   mesh.grid with fields:
    %       - nX, nY, nZ   : number of cells per axis
    %       - gMin, gMax   : grid bbox (same as mesh.globalMin/Max)
    %       - cellSize     : [dx, dy, dz]
    %       - cellFaces    : cell array {nX*nY*nZ, 1} of face index lists
    
    minXYZ = mesh.minXYZ;
    maxXYZ = mesh.maxXYZ;
    nFaces = size(mesh.F, 1);
    
    gMin = mesh.globalMin;
    gMax = mesh.globalMax;
    gSize = gMax - gMin;
    
    if nargin < 2 || isempty(targetCellsPerDim)
        % heuristic: about N^(1/3) cells per axis
        targetCellsPerDim = max(8, round(nFaces^(1/3)));  % clamp to at least 8
    end
    
    nX = targetCellsPerDim;
    nY = targetCellsPerDim;
    nZ = targetCellsPerDim;
    
    % Avoid zero division
    gSize(gSize == 0) = 1;
    
    cellSize = gSize ./ [nX, nY, nZ];
    
    nCells = nX * nY * nZ;
    cellFaces = cell(nCells, 1);
    
    % Map triangle AABBs to cell indices
    startIdx = floor((minXYZ - gMin) ./ cellSize) + 1;
    endIdx   = floor((maxXYZ - gMin) ./ cellSize) + 1;
    
    % Clamp indices
    startIdx = max(startIdx, 1);
    endIdx   = min(endIdx, [nX, nY, nZ]);
    
    for f = 1:nFaces
        ix1 = startIdx(f,1); ix2 = endIdx(f,1);
        iy1 = startIdx(f,2); iy2 = endIdx(f,2);
        iz1 = startIdx(f,3); iz2 = endIdx(f,3);
        
        for ix = ix1:ix2
            for iy = iy1:iy2
                for iz = iz1:iz2
                    cIdx = sub2ind([nX, nY, nZ], ix, iy, iz);
                    cellFaces{cIdx}(end+1) = f;   %#ok<AGROW>
                end
            end
        end
    end
    
    mesh.grid.nX       = nX;
    mesh.grid.nY       = nY;
    mesh.grid.nZ       = nZ;
    mesh.grid.gMin     = gMin;
    mesh.grid.gMax     = gMax;
    mesh.grid.cellSize = cellSize;
    mesh.grid.cellFaces = cellFaces;
    
    mesh.gridBuilt = true;
end


function [distance] = IdentifyMainArea(TR, distance)
    % distance: Nvert x 1, may contain NaNs for verts to ignore.
    % OUTPUT:
    %   distance: Nvert x 1, NaN for verts not in the main connected area
    %             (and for any originally NaN entries).
    
    % Keep a copy of original distance
    distance_orig = distance;
    
    %% 1. Remove faces that touch NaN vertices
    vertices2remove = find(isnan(distance_orig));
    [~, faceidx] = ismember(TR.ConnectivityList, vertices2remove);
    faces2keep = all(faceidx == 0, 2);              % faces with no NaN vertices
    kept_faces = TR.ConnectivityList(faces2keep, :);
    
    % Build compact mesh (first reindexing)
    [vinds, ~, indn] = unique(kept_faces);
    faces    = reshape(indn, [], 3);                % faces in local indexing
    vertices = TR.Points(vinds, :);                 % local vertices
    
    %% 2. Remove islands / keep largest connected component
    E = [faces(:,1:2); faces(:,2:3); faces(:,[3,1])];
    E = unique([E; E(:,2:-1:1)], 'rows');           % undirected edges
    
    W = sparse(E(:,1), E(:,2), 1, size(vertices,1), size(vertices,1));
    G = graph(W);
    [bin, binsize] = conncomp(G);                  % connected components
    
    % Keep the component with largest size
    mainCompIndex = find(binsize == max(binsize), 1, 'first');
    idx = (bin == mainCompIndex);                  % logical mask in local-1 indexing
    
    vert_indices_org = find(idx);                  % local vertex indices in `vertices`
    
    % Keep faces that have at least one vertex in the main component
    [~, faceidx_zero] = ismember(faces(:,1:3), vert_indices_org);
    faces2keep = ~all(faceidx_zero == 0, 2);
    kept_faces = faces(faces2keep, :);
    
    % Second reindexing: build vertices2 from just the kept faces
    [vinds2, ~, indn] = unique(kept_faces);
    faces2    = reshape(indn, [], 3);              %#ok<NASGU>  % if you need it later
    vertices2 = vertices(vinds2, :);               %#ok<NASGU>
    
    %% 3. Map back to original vertex indices and build full distance
    % vinds:  indices into TR.Points for the first compact mesh
    % vinds2: indices into `vertices` for the second compact mesh
    % So final kept vertices in original indexing:
    orig_keep_idx = vinds(vinds2);                 % indices into TR.Points / distance_orig
    
    % Start with all NaNs, then fill only kept vertices
    distance = nan(size(distance_orig));
    distance(orig_keep_idx) = distance_orig(orig_keep_idx);
    
end


function [TR,Mesh] = RemoveIslands(TR)
    % TR: triangulation structure
    % OUTPUT:
    %   TR: TR structure with signle connectivity network.
    faces = TR.ConnectivityList;
    vertices = TR.Points;
    
    % Remove islands / keep largest connected component
    E = [faces(:,1:2); faces(:,2:3); faces(:,[3,1])];
    E = unique([E; E(:,2:-1:1)], 'rows');           % undirected edges
    
    W = sparse(E(:,1), E(:,2), 1, size(vertices,1), size(vertices,1));
    G = graph(W);
    [bin, binsize] = conncomp(G);                  % connected components
    
    % Keep the component with largest size
    mainCompIndex = find(binsize == max(binsize), 1, 'first');
    idx = (bin == mainCompIndex);                  % logical mask in local-1 indexing
    
    vert_indices_org = find(idx);                  % local vertex indices in `vertices`
    
    % Keep faces that have at least one vertex in the main component
    [~, faceidx_zero] = ismember(faces(:,1:3), vert_indices_org);
    faces2keep = ~all(faceidx_zero == 0, 2);
    kept_faces = faces(faces2keep, :);
    
    % Second reindexing: build vertices2 from just the kept faces
    [vinds2, ~, indn] = unique(kept_faces);
    faces2    = reshape(indn, [], 3);              %#ok<NASGU>  % if you need it later
    vertices2 = vertices(vinds2, :);               %#ok<NASGU>
    
    TR = triangulation(faces2, vertices2);
    Mesh = surfaceMesh(TR.Points,TR.ConnectivityList);
    
end
