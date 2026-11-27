% use this to align a mesh to your ground truth


[FileName,PathName] = uigetfile('*.ply','Select the GROUND TRUTH mesh');
GT = readSurfaceMesh(fullfile(PathName, FileName));

[FileName,PathName] = uigetfile('*.ply','Select the COMPARISON mesh');
Scan = readSurfaceMesh(fullfile(PathName, FileName));

Options.epsilon = 1e-3; %make smaller to refine fit
Options.ShowPlots = 1; %turn off to speed up
Options.IgnoreBoundary = 1; %On if one mesh is smaller than another
Options.UseDistance = 1;  %keep on
Options.UseNormal = 1; %turn on for round objects
Options.UseCurvature = 1; %keep off for speed. maybe use for bumpy objects
Options.CurvatureNeighbour=100;
Options.Iterations = 50; %increase for better fit
Options.MovingLandMarks = [];
Options.StationaryLandMarks = [];
Options.Minimisation = 'Point';

[StiffMovedSTL, ~, ~, ~, ~] = Stiff_ICP2(triangulation(double(GT.Faces),GT.Vertices), triangulation(double(Scan.Faces),Scan.Vertices), Options);

OutputMesh = surfaceMesh(StiffMovedSTL.Points,Scan.Faces,VertexColors=Scan.VertexColors);
writeSurfaceMesh(OutputMesh,'OutputMesh.ply')