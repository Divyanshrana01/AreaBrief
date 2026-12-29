// How our street map looks: shapes, widths and colours, by day and by night. The front page and the listings page
// both load this file. Each page sets SHRINK and CLOSER first. A page that does not shrink its map uses 1 and 0.

// GeoJSON is the standard shape for map data: a list of features, each with a place and some facts.
const collection = features => ({type: "FeatureCollection", features});
const feature = (type, coordinates, properties = {}) => ({type: "Feature", properties, geometry: {type, coordinates}});

// Our own street map style. It holds shapes and widths only. The colours are in LOOK below.
const kind = (...names) => ["match", ["get", "class"], names, true, false];
const byZoom = (far, near) => ["interpolate", ["exponential", 1.6], ["zoom"],
  5 + CLOSER, far * .4 / SHRINK, 12 + CLOSER, far / SHRINK, 18 + CLOSER, near / SHRINK];
const line = (id, filter, width, more = {}, minzoom = 0) => ({id, type: "line", minzoom, source: "streets", "source-layer": "transportation", filter,
  layout: {"line-cap": "round", "line-join": "round"}, paint: {"line-width": width, ...more}});
const land = (id, layer, filter) => ({id, type: "fill", source: "streets", "source-layer": layer, ...(filter && {filter})});
const BIG = ["primary", "trunk", "motorway"], MIDDLE = ["secondary", "tertiary"];
const STYLE = {
  version: 8,
  transition: {duration: 0},  // colours change at once; setMode() does the fading
  glyphs: "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf",
  sources: {streets: {type: "vector", url: "https://tiles.openfreemap.org/planet"}},
  layers: [
    {id: "ground", type: "background"},
    land("grass", "landcover", kind("grass", "wood", "wetland")),
    land("park", "park"),
    land("play", "landuse", kind("pitch", "cemetery", "track", "playground")),
    // Built-up areas, only from far away. At night they are the glow of the towns.
    {...land("towns", "landuse", kind("residential", "suburb", "neighbourhood", "quarter")), maxzoom: 10.5 + CLOSER},
    land("water", "water"),
    {id: "river", type: "line", source: "streets", "source-layer": "waterway", paint: {"line-width": byZoom(1, 8)}},
    line("rail", kind("rail"), byZoom(.7, 4)),
    line("glow", kind(...BIG, ...MIDDLE), byZoom(11, 90), {"line-blur": byZoom(10, 80)}),
    line("lanes", kind("minor", "service"), byZoom(.7, 14)),
    line("roads", kind(...MIDDLE), byZoom(1.8, 24)),
    line("main", kind(...BIG), byZoom(2.8, 30)),
    // A dash with no length and round ends is a dot, so a dashed line becomes a row of street lamps.
    line("lamps", kind("minor", ...BIG, ...MIDDLE), byZoom(.9, 5), {"line-dasharray": [0, 5]}, 12 + CLOSER),
    // The borders of England, Wales and Scotland.
    {id: "borders", type: "line", source: "streets", "source-layer": "boundary", maxzoom: 9 + CLOSER,
      filter: ["all", ["==", ["get", "admin_level"], 4], ["!=", ["get", "maritime"], 1]], paint: {"line-width": 1.2 / SHRINK, "line-dasharray": [3, 2]}},
  ],
};

// Every colour on the map: [layer, property, by day, by night].
const LOOK = [
  ["ground", "background-color", "#f1ede1", "#1a2433"],
  ["grass", "fill-color", "#cfe0c5", "#1a2c33"],
  ["park", "fill-color", "#cfe0c5", "#1a2c33"],
  ["play", "fill-color", "#d9e6cf", "#1d3036"],
  ["water", "fill-color", "#b4d6e6", "#0d1726"],
  ["river", "line-color", "#b4d6e6", "#0d1726"],
  ["towns", "fill-color", "#ded6c4", "#6b4a2c"],
  ["borders", "line-color", "#8d978f", "#7485a0"],
  ["rail", "line-color", "#b9beb9", "#324056"],
  ["lanes", "line-color", "#f8f7f3", "#2b374b"],
  ["roads", "line-color", "#ffffff", "#5a4d47"],
  ["main", "line-color", "#ffffff", "#8a6446"],
  ["glow", "line-color", "#ff9d45", "#ff9d45"],
  ["glow", "line-opacity", 0, .38],
  ["lamps", "line-color", "#ffe0a8", "#ffe0a8"],
  ["lamps", "line-opacity", 0, .95],
  ["shade", "raster-opacity", .42, 0],
  ["outside", "fill-color", "#f4f6f5", "#111927"],
  ["buildings", "fill-extrusion-opacity", 1, 1],
  ["buildings", "fill-extrusion-color", "#fffefa", "#26324a"],
  ["windows", "fill-extrusion-opacity", 0, 1],
  ["roofs", "fill-extrusion-color", "#2b3850", "#2b3850"],
  ["roofs", "fill-extrusion-opacity", 0, 1],
  ["street-names", "text-color", "#20292b", "#f0e6d6"],
  ["street-names", "text-halo-color", "#ffffff", "#111927"],
  ["cities", "text-color", "#20292b", "#fff3dd"],
  ["cities", "text-halo-color", "#f1ede1", "#111927"],
  ["focus", "line-color", "#20292b", "#f0e6d6"],
  ["hits", "circle-color", "#6d7a7d", "#aab6c8"],
  ["hits", "circle-stroke-color", "#ffffff", "#111927"],
];
// The afternoon sun: its compass direction, and how high it stands above the ground, in degrees.
const SUN = {from: 226, height: 34};

// Street names lie flat on the road.
const STREET_NAMES = {id: "street-names", type: "symbol", source: "streets", "source-layer": "transportation_name", minzoom: 14.4 + CLOSER,
  layout: {"symbol-placement": "line", "text-field": ["get", "name"], "text-font": ["Noto Sans Bold"], "text-size": byZoom(8, 17), "text-pitch-alignment": "map"},
  paint: {"text-halo-width": 1.6 / SHRINK}};

const isNight = () => document.documentElement.dataset.mode === "night";
// Sunlight by day, a weak glow by night.
const light = () => isNight() ? {anchor: "map", color: "#f2f5ff", intensity: .12, position: [1.5, 0, 0]}
  : {anchor: "map", color: "#ffffff", intensity: .34, position: [1.5, SUN.from, 90 - SUN.height]};

// A piece of wall at night: rows of windows, some lit. Each building uses one of three, so they do not all match.
function wall() {
  const pen = document.createElement("canvas").getContext("2d");
  pen.canvas.width = pen.canvas.height = 64;
  pen.fillStyle = "#26324a"; pen.fillRect(0, 0, 64, 64);
  for (let x = 1; x < 64; x += 8) for (let y = 1; y < 64; y += 8) {
    pen.fillStyle = Math.random() < .5 ? ["#ffd384", "#ffbf5e", "#ffe8bf"][Math.floor(Math.random() * 3)] : "#33415c";
    pen.fillRect(x, y, 5, 5);
  }
  return pen.getImageData(0, 0, 64, 64);
}
