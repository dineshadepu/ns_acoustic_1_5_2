f = 100000.0; //  45 kHz
c = 1484000000; // c in µm/s
lambda = c / f;

length_fraction = 2.0;
dampen_fraction = 1.0;
domain_width = 2000;
particle_radius = 5;

domain_length = lambda * length_fraction;
dampen_length = lambda * dampen_fraction;

p1 = newp; Point(p1) = { -domain_length, 0, 0 };
p2 = newp; Point(p2) = { -domain_length, domain_width, 0 };
p3 = newp; Point(p3) = { dampen_length, domain_width, 0 };
p4 = newp; Point(p4) = { dampen_length, 0, 0 };

middle = - domain_length / 2;

p5 = newp; Point(p5) = { middle, domain_width / 2, 0 };
p6 = newp; Point(p6) = { middle, domain_width / 2 + particle_radius, 0 };
p7 = newp; Point(p7) = { middle + particle_radius, domain_width / 2, 0 };
p8 = newp; Point(p8) = { middle, domain_width / 2 - particle_radius, 0 };
p9 = newp; Point(p9) = { middle - particle_radius, domain_width / 2, 0 };

// define curves
inlet = newl; Line(inlet) = { p1, p2 };
l2 = newl; Line(l2) = { p2, p3 };
outlet = newl; Line(outlet) = { p3, p4 };
l4 = newl; Line(l4) = { p4, p1 };

cl = newcl; Curve Loop(cl) = { inlet, l2, outlet, l4 };
s = news; Surface(s) = { cl };

Physical Curve("inlet") = { inlet };
Physical Curve("outlet") = { outlet };
Physical Curve("mantle") = { l2, l4 };
Physical Surface("main") = { s };

Field[1] = Distance;
Field[1].PointsList = { p5 };

Field[2] = Threshold;
Field[2].InField = 1;
Field[2].SizeMin = 40;
Field[2].SizeMax = 40;
Field[2].DistMin = 5;
Field[2].DistMax = 20;

Background Field = 2;

Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 0;

