# DISAMAR orbit viewer

Open `orbit_3d_viewer.html` in a browser with WebGL 2. The renderer, maps and data are local. Cinema and Pinpoint use the same exported points for three orbits and the combined Canadian scene.

- **Cinema** opens over the Atlas Mountains with the Saharan dust layer visible above the terrain. Drag to orbit, pinch or scroll to zoom and Shift-drag to tilt. Pick a ring or tap Earth to inspect a sample. The flyover lasts about 43 seconds. H hides the controls and Escape restores them.
- **Side view** shows a section through the scene’s main dust or smoke plume. Open it from an aerosol reading to centre the section on that point. Drag from west to east or use the arrow keys to inspect nearby samples. Change scenes or move the sunlight slider while in Side view. Choose Globe or press Escape to return.
- **Layers** starts with haze at full strength and clouds at 12% to make particles easier to see. Cloud markers appear at 25% or higher, or when only clouds are visible. Turn the particle slider down to zero to sample clouds across the globe.
- **Pinpoint** keeps the original point plots, reference products, comparison presets, altitude filters and point controls. The DEM layer also shades the terrain beneath the points without changing their coordinates or hiding low-altitude samples.

## Reading the heights

Sea level is the zero of the altitude scale. The marker shows how far the aerosol layer midpoint is above the ground. Tap it to see its altitude above sea level and the local ground elevation together. Subtracting the surface elevation for the same satellite pixel gives the height above local ground. For example, the Sahara marker has a midpoint of about 755 m above sea level and ground at 407 m. The midpoint is about 348 m above the terrain.

The globe starts with 10× vertical exaggeration for both land and atmosphere. Under Layers, set Vertical scale to 1× for true proportions, or switch Terrain relief off for a smooth reference globe. Side view stretches the vertical axis independently and labels it in real kilometres. Its default sections are centred on 27° N over the Sahara and 54° N over Canada. A strip spanning 0.6° to either side of the selected latitude supplies the data. The cursor selects an exported sample near the strongest local band within the labelled height range. Areas with no nearby sample have no height reading.

Cinema uses 5-band aerosol mid-height, optical depth and UV aerosol index for the haze. The warm colours help distinguish atmospheric particles from the cooler ESA clouds. The viewer smooths the observations horizontally and draws a soft vertical distribution around each midpoint, clipped at local terrain. At low camera angles the display reduces haze opacity to keep ridges visible. The plume thickness, lighting and fine texture are illustrative. The terrain trace follows the central latitude of the strip. Neighbouring parallels are offset vertically for foreground shading. A selected point may fall slightly north or south of the trace. The exports do not resolve a vertical concentration profile or give surface PM2.5 concentrations. The cloud layer uses cloud fraction and top height with an illustrative background. See [credits](globe/NOTICE.txt).

## Earth maps

The viewer uses the July 2004 [NASA Blue Marble base map](https://science.nasa.gov/earth/earth-observatory/blue-marble-next-generation/base-map/) as a summer backdrop. The matching [topography map](https://science.nasa.gov/earth/earth-observatory/blue-marble-next-generation/topography-bathymetry-maps/) covers elevations from sea level to 6,400 m. Terrain readings are approximate and peaks above that ceiling are clipped. Tap outside the satellite coverage for an approximate elevation from the global map. The original satellite surface altitudes still determine the particle height readouts.

The global colour and height maps are 8100 × 4050. At close range, a 30° window loads local full-resolution colour and slope detail from the 21600 × 10800 sources. Geometry and terrain picking stay on the global grid to keep ridge positions stable. Devices with smaller texture limits or very little memory use the original colour map and a reduced elevation grid.

These assets ship with the viewer. To regenerate them, download the two JPEGs in [the credits](globe/NOTICE.txt) and run `python3 pack_earth.py world.200407.3x21600x10800.jpg gebco_08_rev_elev_21600x10800.jpg` with libjpeg’s command-line tools installed. This creates `globe/earth-detail.js` and `globe/tiles/` for offline use.

## City lights

Select the moon next to Sunlight to see the night side. The City lights switch under Layers controls the [NASA Black Marble 2016 grayscale composite](https://science.nasa.gov/earth/earth-observatory/earth-at-night/maps/). The lights are a historical backdrop. The renderer simulates their colour, glow and fine glints. Those details do not locate individual lamps or measure conditions on the date of the orbit.

The 13,500 × 6,750 global night grid is split across two textures. At close range the local viewer reads a 24° × 18° window from the 500 m source tiles as you pan. The Bubble keeps 500 m data around the Sahara, eastern Canada and Alberta. Both versions reduce resolution on constrained devices and retain a smaller fallback map. Only night-light brightness is quantized for these files. Values below 10 on the 0–255 display scale are omitted and the remainder use 15 levels.

To rebuild, download the 2016 grayscale GeoTIFFs at the link above, retaining their filenames. With NumPy and Pillow installed, run `python3 pack_lights.py /path/to/grids` to create `globe/lights/` from the 3 km map and all eight tiles. Adding `--web /path/to/output` produces the smaller `viirs.json` for the hosted viewer from the 3 km grid and four northern tiles.

## Updating the data

Keep the HTML, `globe/` and `data/` together. The viewer expects `data/coastlines.json` and the `data/orbit*_meta.json` and `data/orbit*_layers.bin` pairs. Large local orbit files are ignored by Git.

After re-exporting, run these commands from this directory.

1. `python3 pack_surface.py` matches the exported coordinates and mid-heights against the corresponding `../out/orbit*_zero_l2_5band_fullswath_clean.nc` files. It needs NumPy, SciPy and h5py. It packs surface elevations rounded to the nearest metre into `globe/surface.js`. An order-sensitive checksum guards against stale matches. The viewer omits above-ground readings when elevation data are unavailable.
2. `python3 pack_orbits.py` creates lossless local JavaScript copies in `data/` for direct file opening. A local HTTP server uses the original binaries instead.


## Refreshing browser assets

After changing the viewer scripts, styles, globe maps or thumbnails, run `python3 refresh_viewer_assets.py`. The script updates the asset URLs based on file contents. This keeps the interface and renderer in sync when a browser has an older version cached.
