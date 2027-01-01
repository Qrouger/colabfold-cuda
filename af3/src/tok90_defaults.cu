// Host-only defaults for tk90's dispatch switches.
//
// These values are read once, on the host, to pick a kernel; no device code
// reads them.  Holding them in a header meant a one-digit edit recompiled the
// driver translation unit -- the longest pole in the build -- and emitted a
// byte-identical device image.  Keeping them in a translation unit of their
// own costs one tiny object and a relink instead.
//
// Command-line and environment overrides are unchanged: tok90.cuh still reads
// AF3_TOK_* first and only falls back to these.
namespace tk90 {
int tok5s3qW4Default() { return 1; }
}  // namespace tk90
