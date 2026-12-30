// How our street map looks and moves, by day and by night. The front page and the chat page both load this file.
// Each page sets SHRINK and CLOSER first. A page that does not shrink its map uses 1 and 0.

// The map cannot read the design system by itself. So take the hues from there and mix the shades here:
// the first number is how strong a shade is, the second is how light it is.
const shades = hue => (strong, bright) => `hsl(${token(hue)} ${strong}% ${bright}%)`;
const warm = shades("warm"), grass = shades("grass"), water = shades("water");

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
  ["ground", "background-color", warm(36, 91), warm(4, 15)],
  ["grass", "fill-color", grass(30, 82), grass(4, 17)],
  ["park", "fill-color", grass(30, 82), grass(4, 17)],
  ["play", "fill-color", grass(32, 86), grass(4, 19)],
  ["water", "fill-color", water(50, 80), water(4, 8)],
  ["river", "line-color", water(50, 80), water(4, 8)],
  ["towns", "fill-color", warm(28, 82), warm(42, 30)],
  ["borders", "line-color", warm(4, 57), warm(4, 50)],
  ["rail", "line-color", warm(4, 74), warm(5, 26)],
  ["lanes", "line-color", warm(26, 97), warm(4, 22)],
  ["roads", "line-color", warm(0, 100), warm(12, 32)],
  ["main", "line-color", warm(0, 100), warm(33, 41)],
  ["glow", "line-color", warm(100, 64), warm(100, 64)],
  ["glow", "line-opacity", 0, .38],
  ["lamps", "line-color", warm(100, 83), warm(100, 83)],
  ["lamps", "line-opacity", 0, .95],
  ["shade", "raster-opacity", .38, 0],
  ["buildings", "fill-extrusion-opacity", 1, 1],
  ["buildings", "fill-extrusion-color", warm(100, 99), warm(4, 21)],
  ["windows", "fill-extrusion-opacity", 0, 1],
  ["roofs", "fill-extrusion-color", warm(5, 24), warm(5, 24)],
  ["roofs", "fill-extrusion-opacity", 0, 1],
  ["street-names", "text-color", warm(5, 14), warm(46, 89)],
  ["street-names", "text-halo-color", warm(0, 100), warm(4, 10)],
  ["cities", "text-color", warm(5, 14), warm(100, 93)],
  ["cities", "text-halo-color", warm(36, 91), warm(4, 10)],
  ["focus", "line-color", warm(5, 14), warm(46, 89)],
  ["hits", "circle-color", warm(4, 54), warm(5, 60)],
  ["hits", "circle-stroke-color", warm(0, 100), warm(4, 10)],
];
// The afternoon sun: its compass direction, and how high it stands above the ground, in degrees.
const SUN = {from: 226, height: 34};

// Street names lie flat on the road.
const STREET_NAMES = {id: "street-names", type: "symbol", source: "streets", "source-layer": "transportation_name", minzoom: 14.4 + CLOSER,
  layout: {"symbol-placement": "line", "text-field": ["get", "name"], "text-font": ["Noto Sans Bold"], "text-size": byZoom(8, 17), "text-pitch-alignment": "map"},
  paint: {"text-halo-width": 1.6 / SHRINK}};

// Sunlight by day, a weak glow by night.
const light = () => isNight() ? {anchor: "map", intensity: .12, position: [1.5, 0, 0]}
  : {anchor: "map", intensity: .34, position: [1.5, SUN.from, 90 - SUN.height]};

// A piece of wall at night: rows of windows, some lit. Each building uses one of three, so they do not all match.
function wall() {
  const pen = document.createElement("canvas").getContext("2d");
  pen.canvas.width = pen.canvas.height = 64;
  pen.fillStyle = warm(4, 21); pen.fillRect(0, 0, 64, 64);
  const lit = [warm(100, 68), warm(100, 76), warm(100, 87)], dark = warm(5, 28);
  for (let x = 1; x < 64; x += 8) for (let y = 1; y < 64; y += 8) {
    pen.fillStyle = Math.random() < .5 ? lit[Math.floor(Math.random() * 3)] : dark;
    pen.fillRect(x, y, 5, 5);
  }
  return pen.getImageData(0, 0, 64, 64);
}

// Drawings for the maps and for the switches on the front page. One drawing serves all, so they always match.
// They become pictures, which cannot follow day and night, so each has a white edge that shows up on both.
const INK = warm(5, 14), WHITE = warm(0, 100), GREY = warm(4, 48), RED = shades("red")(58, 42);
const CAR = `<path d="M6.5 11.2 8 7.6q.4-.9 1.4-.9h5.2q1 0 1.4.9l1.5 3.6q1.2.3 1.2 1.5v3.5h-1.5v1.3h-2v-1.3H8.8v1.3h-2v-1.3H5.3v-3.5q0-1.2 1.2-1.5zM8.3 11h7.4l-1-2.6H9.3z" fill="${WHITE}" fill-rule="evenodd"/>`;
const ICONS = {
  store: `<circle cx="12" cy="12" r="10.8" fill="${WHITE}" stroke="${INK}" stroke-width="1.5"/>
    <path d="M4.8 6.5h2.2l1.9 7.6h7.2l1.7-5.4H7.7" fill="none" stroke="${INK}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="9.8" cy="17.2" r="1.4" fill="${INK}"/><circle cx="15.2" cy="17.2" r="1.4" fill="${INK}"/>`,
  station: `<circle cx="12" cy="12" r="11" fill="${INK}" stroke="${WHITE}" stroke-width="1.5"/>
    <path d="M9.8 5.5h4.4q2 0 2 2v5.7q0 1.8-1.8 1.8H9.6q-1.8 0-1.8-1.8V7.5q0-2 2-2z" fill="${WHITE}"/><path d="M9.2 8h5.6v2.7H9.2z" fill="${INK}"/>
    <circle cx="10" cy="12.8" r=".9" fill="${INK}"/><circle cx="14" cy="12.8" r=".9" fill="${INK}"/>
    <path d="M9.4 16l-1.5 2.3M14.6 16l1.5 2.3" stroke="${WHITE}" stroke-width="1.4" stroke-linecap="round"/>`,
  bus: `<circle cx="12" cy="12" r="10.8" fill="${WHITE}" stroke="${INK}" stroke-width="1.5"/>
    <path d="M7.8 5.8h8.4q1.6 0 1.6 1.6v8.4H6.2V7.4q0-1.6 1.6-1.6zM7.4 15.8h2.1v2.1H7.4zM14.5 15.8h2.1v2.1h-2.1z" fill="${INK}"/><path d="M7.8 7.8h8.4v3.7H7.8z" fill="${WHITE}"/>
    <circle cx="8.9" cy="13.7" r=".9" fill="${WHITE}"/><circle cx="15.1" cy="13.7" r=".9" fill="${WHITE}"/>`,
  tram: `<circle cx="12" cy="12" r="11" fill="${INK}" stroke="${WHITE}" stroke-width="1.5"/>
    <path d="M9.4 4.4h5.2M12 4.4v2.2M7.4 18.2h9.2" stroke="${WHITE}" stroke-width="1.3" stroke-linecap="round"/>
    <path d="M9.6 6.6h4.8q1.8 0 1.8 1.8v5.8q0 1.8-1.8 1.8H9.6q-1.8 0-1.8-1.8V8.4q0-1.8 1.8-1.8z" fill="${WHITE}"/><path d="M9.2 8.7h5.6v3H9.2z" fill="${INK}"/>
    <circle cx="10" cy="13.8" r=".8" fill="${INK}"/><circle cx="14" cy="13.8" r=".8" fill="${INK}"/>`,
  hit: `<circle cx="12" cy="12" r="11" fill="${GREY}" stroke="${WHITE}" stroke-width="1.5"/>${CAR}`,
  // A fatal collision has another shape as well as another colour, for people who cannot see red.
  fatal: `<path d="M12 2.2 22.6 21H1.4z" fill="${RED}" stroke="${WHITE}" stroke-width="1.7" stroke-linejoin="round"/>
    <path d="M12 9v5.5" stroke="${WHITE}" stroke-width="2.2" stroke-linecap="round"/><circle cx="12" cy="17.8" r="1.3" fill="${WHITE}"/>`,
};
const svg = art => `<svg xmlns="http://www.w3.org/2000/svg" width="72" height="72" viewBox="0 0 24 24" aria-hidden="true">${art}</svg>`;
// "Chester Rail Station" is too long for a map.
const stationName = name => name.replace(/ Rail Station$/, "");

// Some people ask their device for less movement. For them the map jumps instead of flying.
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

// Fly to a view. A flight with fewer than 24 pictures a second looks broken, so a slow device goes straight to the end.
function fly(map, view, duration) {
  if (calm) return map.jumpTo(view);
  map.flyTo({...view, duration, essential: true});
  let flying = true, drawn = 0, since = performance.now();
  map.once("moveend", () => { flying = false; });  // it arrived, or someone took hold of the map
  requestAnimationFrame(function count(now) {
    if (!flying || !map.isMoving()) return;
    drawn++;
    const seconds = (now - since) / 1000;
    if (seconds >= .5) {
      if (drawn / seconds < 24) return map.jumpTo(view);
      drawn = 0;
      since = now;
    }
    requestAnimationFrame(count);
  });
}
