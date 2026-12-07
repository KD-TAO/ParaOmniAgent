// A ZIP file built in the browser, with no library and no compression.
//
// Entries are stored (method 0) with a correct CRC32, paths use "/" only, and
// the layout is the one the server's importer accepts: trajectory.json at the
// root plus media/… files. No zip64: the export is capped well below 4 GB.

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1;
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(bytes) {
  let c = 0xFFFFFFFF;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xFF] ^ (c >>> 8);
  return (c ^ 0xFFFFFFFF) >>> 0;
}

function dosTime(date) {
  const year = Math.max(1980, date.getFullYear());
  return {
    time: (date.getHours() << 11) | (date.getMinutes() << 5) | (date.getSeconds() >> 1),
    date: ((year - 1980) << 9) | ((date.getMonth() + 1) << 5) | date.getDate(),
  };
}

function writer(size) {
  const buffer = new Uint8Array(size);
  const view = new DataView(buffer.buffer);
  let at = 0;
  return {
    u16(value) { view.setUint16(at, value, true); at += 2; },
    u32(value) { view.setUint32(at, value >>> 0, true); at += 4; },
    bytes(src) { buffer.set(src, at); at += src.length; },
    get offset() { return at; },
    get buffer() { return buffer; },
  };
}

/**
 * entries: [{name, data: Uint8Array}] — names must already be valid relative
 * posix paths. Returns a Blob.
 */
export function makeZip(entries) {
  const now = dosTime(new Date());
  const encoder = new TextEncoder();
  const prepared = entries.map((entry) => {
    const name = encoder.encode(entry.name);
    return { name, data: entry.data, crc: crc32(entry.data) };
  });
  const localSize = prepared.reduce((sum, e) => sum + 30 + e.name.length + e.data.length, 0);
  const centralSize = prepared.reduce((sum, e) => sum + 46 + e.name.length, 0);
  const out = writer(localSize + centralSize + 22);
  const offsets = [];

  for (const entry of prepared) {
    offsets.push(out.offset);
    out.u32(0x04034B50);
    out.u16(20);          // version needed
    out.u16(0x0800);      // UTF-8 names
    out.u16(0);           // stored
    out.u16(now.time);
    out.u16(now.date);
    out.u32(entry.crc);
    out.u32(entry.data.length);
    out.u32(entry.data.length);
    out.u16(entry.name.length);
    out.u16(0);
    out.bytes(entry.name);
    out.bytes(entry.data);
  }
  const centralStart = out.offset;
  prepared.forEach((entry, index) => {
    out.u32(0x02014B50);
    out.u16(20);          // version made by
    out.u16(20);          // version needed
    out.u16(0x0800);
    out.u16(0);
    out.u16(now.time);
    out.u16(now.date);
    out.u32(entry.crc);
    out.u32(entry.data.length);
    out.u32(entry.data.length);
    out.u16(entry.name.length);
    out.u16(0);           // extra
    out.u16(0);           // comment
    out.u16(0);           // disk
    out.u16(0);           // internal attrs
    out.u32(0);           // external attrs
    out.u32(offsets[index]);
    out.bytes(entry.name);
  });
  const centralEnd = out.offset;
  out.u32(0x06054B50);
  out.u16(0);
  out.u16(0);
  out.u16(prepared.length);
  out.u16(prepared.length);
  out.u32(centralEnd - centralStart);
  out.u32(centralStart);
  out.u16(0);
  return new Blob([out.buffer], { type: 'application/zip' });
}

export function isSafeZipPath(name) {
  if (typeof name !== 'string' || !name) return false;
  if (name.startsWith('/') || name.includes('\\') || name.includes('\0')) return false;
  if (/(^|\/)\.\.(\/|$)/.test(name)) return false;
  if (name.endsWith('/')) return false;
  return true;
}
