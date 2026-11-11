-- Rebuild Cartographer submaps from recorded scans at 1 cm per grid cell.
include "fliftbot_2d_offline.lua"
TRAJECTORY_BUILDER_2D.submaps.grid_options_2d.resolution = 0.01
return options
