// Stub of ms's number formatting (its fmtShort): the largest unit, rounded.
const UNITS = [["d", 864e5], ["h", 36e5], ["m", 6e4], ["s", 1e3]];

module.exports = function ms(value) {
  for (const [unit, size] of UNITS) {
    if (Math.abs(value) >= size) {
      return Math.round(value / size) + unit;
    }
  }
  return value + "ms";
};
