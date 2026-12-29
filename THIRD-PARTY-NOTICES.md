# Third-Party Notices and Source / Relinking Information

`raw-sr` itself is licensed under the Apache License, Version 2.0 (`LICENSE`).
Binary distributions of `raw-sr` also include or link third-party software under
the licences documented below. This file, `LICENSE`, `NOTICE`, and the verbatim
licence texts in `LICENSES/` are bundled with both the `.deb` and `.AppImage`
packages under `/usr/lib/raw-sr/`.

---

## 1. Copyleft and Weak-Copyleft Runtime Components

### `rawler` 0.8.0 — GNU Lesser General Public License v2.1 (`LGPL-2.1`)

- **Usage:** Statically linked (unmodified) into the `raw-sr` desktop binary via `raw-sr-engine`.
- **Copyright:** Copyright (C) Daniel Vogelbacher, Pedro Côrte-Real, and `rawler` contributors (including portions derived from LibRaw, RawSpeed, and dcraw under LGPL-2.1).
- **Upstream repository:** https://github.com/dnglab/dnglab
- **Licence text:** [`LICENSES/LGPL-2.1.txt`](LICENSES/LGPL-2.1.txt)
- **Corresponding source (LGPL-2.1 Section 6(a) / 6(d)):**
  - The exact crates.io source archive used to build `raw-sr` is distributed on the **same GitHub Release page** as `rawler-0.8.0-source.tar.gz` (SHA-256: `51cb9d46a5b34946878eb236d1180adec0806eee260738ce299517b083a232e8`, matching `desktop/src-tauri/Cargo.lock` and `desktop/engine/Cargo.lock`).
  - The complete corresponding source code of `raw-sr` (including `Cargo.toml`, `Cargo.lock`, `package.json`, `package-lock.json`, and build scripts) is served from the same GitHub Release tag (`v0.5.0-beta.1`).

#### Modifying `rawler` and Relinking `raw-sr` (LGPL-2.1 Section 6)

Because `raw-sr` is open-source Apache-2.0 software with complete build definitions,
any recipient can modify `rawler 0.8.0` and relink `raw-sr` with their modified
library:

1. Download the `raw-sr` source archive for tag `v0.5.0-beta.1` and
   `rawler-0.8.0-source.tar.gz` from the release page, and unpack both:
   ```sh
   tar -xzf raw-sr-0.5.0-beta.1.tar.gz
   tar -xzf rawler-0.8.0-source.tar.gz
   ```
2. Apply your modifications inside the unpacked `rawler-0.8.0/` directory.
3. Append a Cargo patch table to `desktop/src-tauri/Cargo.toml` (and
   `desktop/engine/Cargo.toml` if running engine tests directly):
   ```toml
   [patch.crates-io]
   rawler = { path = "/path/to/rawler-0.8.0" }
   ```
4. Build the frontend and relink the desktop binary (or rebuild `.deb`/`.AppImage` packages):
   ```sh
   cd desktop
   npm ci
   npm run build
   cargo build --release --manifest-path src-tauri/Cargo.toml
   # Or produce updated Linux packages:
   NO_STRIP=true npx tauri build --bundles deb,appimage
   ```
   The relinked executable is written to `desktop/src-tauri/target/release/raw-sr`.

---

### `option-ext` 0.2.0 — Mozilla Public License v2.0 (`MPL-2.0`)

- **Usage:** Statically linked (unmodified) into the `raw-sr` desktop binary via `dirs-sys` / `dirs` / `tauri`.
- **Copyright:** Copyright (C) Simon Ochsenreither and contributors.
- **Upstream repository:** https://github.com/soc/option-ext
- **Licence text:** [`LICENSES/MPL-2.0.txt`](LICENSES/MPL-2.0.txt)
- **Corresponding source (MPL-2.0 Section 3.2(a)):** Distributed on the **same GitHub Release page** as `option-ext-0.2.0-source.tar.gz` (SHA-256: `04744f49eae99ab78e0d5c0b603ab218f515ea8cfe5a456d7629ad883a3b6e7d`, matching `desktop/src-tauri/Cargo.lock`), and available from the upstream repository above.

---

### DCB Demosaicing (`desktop/engine/src/raw/dcb.rs`) — `BSD-3-Clause`

- **Usage:** Adapted from `src/demosaic/dcb_demosaic.cpp` in LibRaw (`e082a6e54497959d758c9fa94c12b0c3bad3c3aa`).
- **Copyright:** Copyright (C) 2010 Jacek Gozdz (cuniek@kft.umcs.lublin.pl).
- **Full notice:** Included verbatim in `NOTICE` and `desktop/engine/THIRD-PARTY-NOTICES.md`.

---

## 2. Linux Packaging Notes (`.deb` vs `.AppImage`)

- **`.deb` package:** Dynamically links against the target distribution's system libraries (`libwebkit2gtk-4.1-0`, `libgtk-3-0`, and their dependencies). No Ubuntu shared libraries are bundled inside the `.deb` package.
- **`.AppImage` package:** Built on Ubuntu 22.04.5 LTS (`glibc 2.35`) and bundles Ubuntu 22.04 shared libraries (GTK 3, WebKitGTK 4.1, GLib, Cairo, Pango, GStreamer, GnuTLS, etc.) for portability across older and newer Linux distributions.
  - The AppImage excludes GTK's TIFF pixbuf loader (`libpixbufloader-tiff.so`, `libtiff.so.5`, and `libjbig.so.0` / GPL-2+); `raw-sr` decodes and encodes TIFFs in Rust.
  - Inside the AppImage, per-package Debian copyright notices are preserved under `usr/share/doc/*/copyright`, full common licence texts are included under `usr/share/common-licenses/`, and the exact Ubuntu 22.04 package manifest is recorded in `usr/lib/raw-sr/APPIMAGE-UBUNTU-PACKAGES.txt`.
  - Complete corresponding Ubuntu 22.04 source packages for all copyleft (LGPL/MPL/GPL-exception) shared libraries bundled inside the AppImage are distributed alongside the AppImage on the same GitHub Release page.

---

## 3. Complete Runtime Rust Crate Inventory (`x86_64-unknown-linux-gnu`)

Verbatim licence texts for non-Apache-2.0 runtime licences (`LGPL-2.1`, `MPL-2.0`,
`Unicode-3.0`, and Dropbox `BSD-3-Clause` for `brotli`/`alloc-no-stdlib`) are
bundled under `LICENSES/`.

| Crate | Version | Licence | Source |
| --- | --- | --- | --- |
| `addr2line` | `0.27.1` | `Apache-2.0 OR MIT` | https://github.com/gimli-rs/addr2line |
| `adler2` | `2.0.1` | `0BSD OR MIT OR Apache-2.0` | https://github.com/oyvindln/adler2 |
| `adler32` | `1.2.0` | `Zlib` | https://github.com/remram44/adler32-rs |
| `adler32furious` | `0.1.2` | `MIT OR Apache-2.0` | https://github.com/srijs/adler32furious |
| `aho-corasick` | `1.1.5` | `Unlicense OR MIT` | https://github.com/BurntSushi/aho-corasick |
| `alloc-no-stdlib` | `2.0.4` | `BSD-3-Clause` | https://github.com/dropbox/rust-alloc-no-stdlib |
| `alloc-no-stdlib` | `3.0.0` | `BSD-3-Clause` | https://github.com/dropbox/rust-alloc-no-stdlib |
| `alloc-stdlib` | `0.2.4` | `BSD-3-Clause` | https://github.com/dropbox/rust-alloc-no-stdlib |
| `alloc-stdlib` | `0.3.0` | `BSD-3-Clause` | https://github.com/dropbox/rust-alloc-no-stdlib |
| `allocator-api2` | `0.2.22` | `MIT OR Apache-2.0` | https://github.com/zakarumych/allocator-api2 |
| `anyhow` | `1.0.105` | `MIT OR Apache-2.0` | https://github.com/dtolnay/anyhow |
| `approx` | `0.5.1` | `Apache-2.0` | https://github.com/brendanzab/approx |
| `arrayvec` | `0.7.9` | `MIT OR Apache-2.0` | https://github.com/bluss/arrayvec |
| `ash` | `0.38.0+1.3.281` | `MIT OR Apache-2.0` | https://github.com/ash-rs/ash |
| `async-broadcast` | `0.7.2` | `MIT OR Apache-2.0` | https://github.com/smol-rs/async-broadcast |
| `async-channel` | `2.5.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/async-channel |
| `async-executor` | `1.14.1` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/async-executor |
| `async-io` | `2.7.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/async-io |
| `async-lock` | `3.5.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/async-lock |
| `async-process` | `2.6.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/async-process |
| `async-recursion` | `1.2.0` | `MIT OR Apache-2.0` | https://github.com/dcchut/async-recursion |
| `async-signal` | `0.2.15` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/async-signal |
| `async-task` | `4.8.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/async-task |
| `async-trait` | `0.1.95` | `MIT OR Apache-2.0` | https://github.com/dtolnay/async-trait |
| `atk` | `0.19.0` | `MIT` | https://github.com/gtk-rs/gtk3-rs |
| `atk-sys` | `0.19.0` | `MIT` | https://github.com/gtk-rs/gtk3-rs |
| `atomic-waker` | `1.1.2` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/atomic-waker |
| `backtrace` | `0.3.77` | `MIT OR Apache-2.0` | https://github.com/rust-lang/backtrace-rs |
| `base64` | `0.22.1` | `MIT OR Apache-2.0` | https://github.com/marshallpierce/rust-base64 |
| `base64` | `0.23.1` | `MIT OR Apache-2.0` | https://github.com/marshallpierce/rust-base64 |
| `bit-set` | `0.11.1` | `Apache-2.0 OR MIT` | https://github.com/contain-rs/bit-vec |
| `bit-set` | `0.8.0` | `Apache-2.0 OR MIT` | https://github.com/contain-rs/bit-set |
| `bit-vec` | `0.10.2` | `Apache-2.0 OR MIT` | https://github.com/contain-rs/bit-vec |
| `bit-vec` | `0.8.0` | `Apache-2.0 OR MIT` | https://github.com/contain-rs/bit-vec |
| `bitflags` | `1.3.2` | `MIT/Apache-2.0` | https://github.com/bitflags/bitflags |
| `bitflags` | `2.13.2` | `MIT OR Apache-2.0` | https://github.com/bitflags/bitflags |
| `bitstream-io` | `4.10.0` | `MIT/Apache-2.0` | https://github.com/tuffy/bitstream-io |
| `blocking` | `1.7.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/blocking |
| `brotli` | `9.1.6` | `BSD-3-Clause AND MIT` | https://github.com/dropbox/rust-brotli |
| `brotli-decompressor` | `5.0.3` | `BSD-3-Clause/MIT` | https://github.com/dropbox/rust-brotli-decompressor |
| `brotli-decompressor` | `6.4.2` | `BSD-3-Clause/MIT` | https://github.com/dropbox/rust-brotli-decompressor |
| `bytemuck` | `1.25.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/Lokathor/bytemuck |
| `bytemuck_derive` | `1.12.1` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/Lokathor/bytemuck |
| `byteorder` | `1.5.1` | `Unlicense OR MIT` | https://github.com/BurntSushi/byteorder |
| `byteorder-lite` | `0.1.0` | `Unlicense OR MIT` | https://github.com/image-rs/byteorder-lite |
| `bytes` | `1.12.2` | `MIT` | https://github.com/tokio-rs/bytes |
| `cairo-rs` | `0.22.11` | `MIT` | https://github.com/gtk-rs/gtk-rs-core |
| `cairo-sys-rs` | `0.22.9` | `MIT` | https://github.com/gtk-rs/gtk-rs-core |
| `camino` | `1.2.6` | `MIT OR Apache-2.0` | https://github.com/camino-rs/camino |
| `cargo-platform` | `0.3.5` | `MIT OR Apache-2.0` | https://github.com/rust-lang/cargo |
| `cargo_metadata` | `0.23.1` | `MIT` | https://github.com/oli-obk/cargo_metadata |
| `cfb` | `0.14.0` | `MIT` | https://github.com/mdsteele/rust-cfb |
| `cfg-if` | `1.0.5` | `MIT OR Apache-2.0` | https://github.com/rust-lang/cfg-if |
| `chrono` | `0.4.46` | `MIT OR Apache-2.0` | https://github.com/chronotope/chrono |
| `codespan-reporting` | `0.11.1` | `Apache-2.0` | https://github.com/brendanzab/codespan |
| `concurrent-queue` | `2.5.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/concurrent-queue |
| `cookie` | `0.18.4` | `MIT OR Apache-2.0` | https://github.com/SergioBenitez/cookie-rs |
| `crc32fast` | `1.5.6` | `MIT OR Apache-2.0` | https://github.com/srijs/rust-crc32fast |
| `crossbeam-channel` | `0.5.17` | `MIT OR Apache-2.0` | https://github.com/crossbeam-rs/crossbeam |
| `crossbeam-deque` | `0.8.8` | `MIT OR Apache-2.0` | https://github.com/crossbeam-rs/crossbeam |
| `crossbeam-epoch` | `0.9.21` | `MIT OR Apache-2.0` | https://github.com/crossbeam-rs/crossbeam |
| `crossbeam-utils` | `0.8.23` | `MIT OR Apache-2.0` | https://github.com/crossbeam-rs/crossbeam |
| `cssparser` | `0.38.0` | `MPL-2.0` | https://github.com/servo/rust-cssparser |
| `ctor` | `1.0.15` | `Apache-2.0 OR MIT` | https://github.com/mmastrac/linktime |
| `darling` | `0.24.1` | `MIT` | https://github.com/TedDriggs/darling |
| `darling_core` | `0.24.1` | `MIT` | https://github.com/TedDriggs/darling |
| `dary_heap` | `0.3.9` | `MIT OR Apache-2.0` | https://github.com/hanmertens/dary_heap |
| `dbus` | `0.9.12` | `Apache-2.0/MIT` | https://github.com/diwic/dbus-rs |
| `deranged` | `0.5.9` | `MIT OR Apache-2.0` | https://github.com/jhpratt/deranged |
| `derive_more` | `2.1.1` | `MIT` | https://github.com/JelteF/derive_more |
| `dirs` | `7.0.0` | `MIT OR Apache-2.0` | https://codeberg.org/dirs/dirs-rs |
| `dirs-sys` | `0.5.0` | `MIT OR Apache-2.0` | https://github.com/dirs-dev/dirs-sys-rs |
| `displaydoc` | `0.2.7` | `MIT OR Apache-2.0` | https://github.com/yaahc/displaydoc |
| `dlopen2` | `0.8.2` | `MIT` | https://github.com/OpenByteDev/dlopen2 |
| `document-features` | `0.2.12` | `MIT OR Apache-2.0` | https://github.com/slint-ui/document-features |
| `dom_query` | `0.30.1` | `MIT` | https://github.com/niklak/dom_query |
| `dpi` | `0.1.2` | `Apache-2.0 AND MIT` | https://github.com/rust-windowing/winit |
| `dtoa` | `1.0.11` | `MIT OR Apache-2.0` | https://github.com/dtolnay/dtoa |
| `dtoa-short` | `0.3.5` | `MPL-2.0` | https://github.com/upsuper/dtoa-short |
| `dunce` | `1.0.5` | `CC0-1.0 OR MIT-0 OR Apache-2.0` | https://gitlab.com/kornelski/dunce |
| `dyn-clone` | `1.0.20` | `MIT OR Apache-2.0` | https://github.com/dtolnay/dyn-clone |
| `either` | `1.19.0` | `MIT OR Apache-2.0` | https://github.com/rayon-rs/either |
| `endi` | `1.1.1` | `MIT` | https://github.com/zeenix/endi |
| `enumflags2` | `0.7.12` | `MIT OR Apache-2.0` | https://github.com/meithecatte/enumflags2 |
| `enumn` | `0.1.14` | `MIT OR Apache-2.0` | https://github.com/dtolnay/enumn |
| `equivalent` | `1.0.3` | `Apache-2.0 OR MIT` | https://github.com/indexmap-rs/equivalent |
| `erased-serde` | `0.4.12` | `MIT OR Apache-2.0` | https://github.com/dtolnay/erased-serde |
| `errno` | `0.3.15` | `MIT OR Apache-2.0` | https://github.com/lambda-fairy/rust-errno |
| `event-listener` | `5.4.2` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/event-listener |
| `event-listener-strategy` | `0.5.4` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/event-listener-strategy |
| `fastrand` | `2.5.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/fastrand |
| `fax` | `0.2.7` | `MIT` | https://github.com/pdf-rs/fax |
| `fdeflate` | `0.3.7` | `MIT OR Apache-2.0` | https://github.com/image-rs/fdeflate |
| `field-offset` | `0.3.8` | `MIT OR Apache-2.0` | https://github.com/Diggsey/rust-field-offset |
| `flate2` | `1.2.0` | `MIT OR Apache-2.0` | https://github.com/rust-lang/flate2-rs |
| `fnv` | `1.0.7` | `Apache-2.0 / MIT` | https://github.com/servo/rust-fnv |
| `foldhash` | `0.1.5` | `Zlib` | https://github.com/orlp/foldhash |
| `foldhash` | `0.2.0` | `Zlib` | https://github.com/orlp/foldhash |
| `form_urlencoded` | `1.2.3` | `MIT OR Apache-2.0` | https://github.com/servo/rust-url |
| `futures-channel` | `0.3.34` | `MIT OR Apache-2.0` | https://github.com/rust-lang/futures-rs |
| `futures-core` | `0.3.34` | `MIT OR Apache-2.0` | https://github.com/rust-lang/futures-rs |
| `futures-executor` | `0.3.34` | `MIT OR Apache-2.0` | https://github.com/rust-lang/futures-rs |
| `futures-io` | `0.3.34` | `MIT OR Apache-2.0` | https://github.com/rust-lang/futures-rs |
| `futures-lite` | `2.7.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/futures-lite |
| `futures-sink` | `0.3.34` | `MIT OR Apache-2.0` | https://github.com/rust-lang/futures-rs |
| `futures-task` | `0.3.34` | `MIT OR Apache-2.0` | https://github.com/rust-lang/futures-rs |
| `futures-util` | `0.3.34` | `MIT OR Apache-2.0` | https://github.com/rust-lang/futures-rs |
| `gdk` | `0.19.0` | `MIT` | https://github.com/gtk-rs/gtk3-rs |
| `gdk-pixbuf` | `0.22.11` | `MIT` | https://github.com/gtk-rs/gtk-rs-core |
| `gdk-pixbuf-sys` | `0.22.9` | `MIT` | https://github.com/gtk-rs/gtk-rs-core |
| `gdk-sys` | `0.19.0` | `MIT` | https://github.com/gtk-rs/gtk3-rs |
| `gdkwayland-sys` | `0.19.0` | `MIT` | https://github.com/gtk-rs/gtk3-rs |
| `gdkx11` | `0.19.0` | `MIT` | https://github.com/gtk-rs/gtk3-rs |
| `gdkx11-sys` | `0.19.0` | `MIT` | https://github.com/gtk-rs/gtk3-rs |
| `getrandom` | `0.3.4` | `MIT OR Apache-2.0` | https://github.com/rust-random/getrandom |
| `getrandom` | `0.4.4` | `MIT OR Apache-2.0` | https://github.com/rust-random/getrandom |
| `gimli` | `0.34.1` | `MIT OR Apache-2.0` | https://github.com/gimli-rs/gimli |
| `gio` | `0.22.11` | `MIT` | https://github.com/gtk-rs/gtk-rs-core |
| `gio-sys` | `0.22.11` | `MIT` | https://github.com/gtk-rs/gtk-rs-core |
| `glib` | `0.22.11` | `MIT` | https://github.com/gtk-rs/gtk-rs-core |
| `glib-macros` | `0.22.11` | `MIT` | https://github.com/gtk-rs/gtk-rs-core |
| `glib-sys` | `0.22.11` | `MIT` | https://github.com/gtk-rs/gtk-rs-core |
| `glob` | `0.3.4` | `MIT OR Apache-2.0` | https://github.com/rust-lang/glob |
| `glow` | `0.16.0` | `MIT OR Apache-2.0 OR Zlib` | https://github.com/grovesNL/glow |
| `gobject-sys` | `0.22.9` | `MIT` | https://github.com/gtk-rs/gtk-rs-core |
| `gpu-alloc` | `0.6.2` | `MIT OR Apache-2.0` | https://github.com/zakarumych/gpu-alloc |
| `gpu-alloc-types` | `0.3.1` | `MIT OR Apache-2.0` | https://github.com/zakarumych/gpu-alloc |
| `gpu-descriptor` | `0.3.2` | `MIT OR Apache-2.0` | https://github.com/zakarumych/gpu-descriptor |
| `gpu-descriptor-types` | `0.2.0` | `MIT OR Apache-2.0` | https://github.com/zakarumych/gpu-descriptor |
| `gtk` | `0.19.0` | `MIT` | https://github.com/gtk-rs/gtk3-rs |
| `gtk-sys` | `0.19.0` | `MIT` | https://github.com/gtk-rs/gtk3-rs |
| `half` | `2.7.1` | `MIT OR Apache-2.0` | https://github.com/VoidStarKat/half-rs |
| `hashbrown` | `0.12.3` | `MIT OR Apache-2.0` | https://github.com/rust-lang/hashbrown |
| `hashbrown` | `0.15.5` | `MIT OR Apache-2.0` | https://github.com/rust-lang/hashbrown |
| `hashbrown` | `0.16.1` | `MIT OR Apache-2.0` | https://github.com/rust-lang/hashbrown |
| `hashbrown` | `0.17.2` | `MIT OR Apache-2.0` | https://github.com/rust-lang/hashbrown |
| `heck` | `0.5.0` | `MIT OR Apache-2.0` | https://github.com/withoutboats/heck |
| `hex` | `0.4.3` | `MIT OR Apache-2.0` | https://github.com/KokaKiwi/rust-hex |
| `hexf-parse` | `0.2.1` | `CC0-1.0` | https://github.com/lifthrasiir/hexf |
| `html5ever` | `0.40.1` | `MIT OR Apache-2.0` | https://github.com/servo/html5ever |
| `http` | `1.6.0` | `MIT OR Apache-2.0` | https://github.com/hyperium/http |
| `iana-time-zone` | `0.1.65` | `MIT OR Apache-2.0` | https://github.com/strawlab/iana-time-zone |
| `icu_collections` | `2.4.0` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `icu_locale_core` | `2.4.0` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `icu_normalizer` | `2.4.0` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `icu_normalizer_data` | `2.4.0` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `icu_properties` | `2.4.0` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `icu_properties_data` | `2.4.0` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `icu_provider` | `2.4.0` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `ident_case` | `1.0.1` | `MIT/Apache-2.0` | https://github.com/TedDriggs/ident_case |
| `idna` | `1.1.0` | `MIT OR Apache-2.0` | https://github.com/servo/rust-url/ |
| `idna_adapter` | `1.2.2` | `Apache-2.0 OR MIT` | https://github.com/hsivonen/idna_adapter |
| `image` | `0.25.10` | `MIT OR Apache-2.0` | https://github.com/image-rs/image |
| `indexmap` | `1.9.3` | `Apache-2.0 OR MIT` | https://github.com/bluss/indexmap |
| `indexmap` | `2.15.0` | `Apache-2.0 OR MIT` | https://github.com/indexmap-rs/indexmap |
| `infer` | `0.22.0` | `MIT` | https://github.com/bojand/infer |
| `is-docker` | `0.2.0` | `MIT` | https://github.com/TheLarkInn/is-docker |
| `is-wsl` | `0.4.0` | `MIT` | https://github.com/TheLarkInn/is-wsl |
| `itertools` | `0.14.0` | `MIT OR Apache-2.0` | https://github.com/rust-itertools/itertools |
| `itoa` | `1.0.19` | `MIT OR Apache-2.0` | https://github.com/dtolnay/itoa |
| `javascriptcore-rs` | `2.1.0` | `MIT` | https://github.com/tauri-apps/javascriptcore-rs |
| `javascriptcore-rs-sys` | `2.1.0` | `MIT` | https://github.com/tauri-apps/javascriptcore-rs |
| `json-patch` | `5.0.0` | `MIT/Apache-2.0` | https://github.com/idubrov/json-patch |
| `jsonptr` | `0.8.2` | `MIT OR Apache-2.0` | https://github.com/chanced/jsonptr |
| `jxl-bitstream` | `1.1.0` | `MIT OR Apache-2.0` | https://github.com/tirr-c/jxl-oxide.git |
| `jxl-coding` | `1.0.1` | `MIT OR Apache-2.0` | https://github.com/tirr-c/jxl-oxide.git |
| `jxl-color` | `0.11.0` | `MIT OR Apache-2.0` | https://github.com/tirr-c/jxl-oxide.git |
| `jxl-frame` | `0.13.3` | `MIT OR Apache-2.0` | https://github.com/tirr-c/jxl-oxide.git |
| `jxl-grid` | `0.6.2` | `MIT OR Apache-2.0` | https://github.com/tirr-c/jxl-oxide.git |
| `jxl-image` | `0.13.0` | `MIT OR Apache-2.0` | https://github.com/tirr-c/jxl-oxide.git |
| `jxl-jbr` | `0.2.1` | `MIT OR Apache-2.0` | https://github.com/tirr-c/jxl-oxide.git |
| `jxl-modular` | `0.11.3` | `MIT OR Apache-2.0` | https://github.com/tirr-c/jxl-oxide.git |
| `jxl-oxide` | `0.12.6` | `MIT OR Apache-2.0` | https://github.com/tirr-c/jxl-oxide.git |
| `jxl-oxide-common` | `1.0.0` | `MIT OR Apache-2.0` | https://github.com/tirr-c/jxl-oxide.git |
| `jxl-render` | `0.12.4` | `MIT OR Apache-2.0` | https://github.com/tirr-c/jxl-oxide.git |
| `jxl-threadpool` | `1.0.0` | `MIT OR Apache-2.0` | https://github.com/tirr-c/jxl-oxide.git |
| `jxl-vardct` | `0.11.1` | `MIT OR Apache-2.0` | https://github.com/tirr-c/jxl-oxide.git |
| `keyboard-types` | `0.8.3` | `MIT OR Apache-2.0` | https://github.com/rust-windowing/keyboard-types |
| `khronos-egl` | `6.0.0` | `MIT/Apache-2.0` | https://github.com/timothee-haudebourg/khronos-egl |
| `lazy_static` | `1.5.1` | `MIT OR Apache-2.0` | https://github.com/rust-lang-nursery/lazy-static.rs |
| `libappindicator` | `0.10.0` | `Apache-2.0 OR MIT` | https://crates.io/crates/libappindicator/0.10.0 |
| `libappindicator-sys` | `0.10.0` | `Apache-2.0 OR MIT` | https://crates.io/crates/libappindicator-sys/0.10.0 |
| `libc` | `0.2.192` | `MIT OR Apache-2.0` | https://github.com/rust-lang/libc |
| `libdbus-sys` | `0.2.7` | `Apache-2.0/MIT` | https://github.com/diwic/dbus-rs |
| `libflate` | `2.3.3` | `MIT` | https://github.com/sile/libflate |
| `libflate_lz77` | `2.3.0` | `MIT` | https://github.com/sile/libflate |
| `libloading` | `0.8.9` | `ISC` | https://github.com/nagisa/rust_libloading/ |
| `libloading` | `0.9.1` | `ISC` | https://github.com/nagisa/rust_libloading/ |
| `linux-raw-sys` | `0.12.1` | `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` | https://github.com/sunfishcode/linux-raw-sys |
| `litemap` | `0.8.3` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `litrs` | `1.1.0` | `MIT OR Apache-2.0` | https://github.com/LukasKalbertodt/litrs |
| `lock_api` | `0.4.14` | `MIT OR Apache-2.0` | https://github.com/Amanieu/parking_lot |
| `log` | `0.4.35` | `MIT OR Apache-2.0` | https://github.com/rust-lang/log |
| `markup5ever` | `0.40.0` | `MIT OR Apache-2.0` | https://github.com/servo/html5ever |
| `matrixmultiply` | `0.3.11` | `MIT/Apache-2.0` | https://github.com/bluss/matrixmultiply/ |
| `md5` | `0.8.1` | `Apache-2.0 OR MIT` | https://github.com/stainless-steel/md5 |
| `memchr` | `2.8.4` | `Unlicense OR MIT` | https://github.com/BurntSushi/memchr |
| `memmap2` | `0.9.12` | `MIT OR Apache-2.0` | https://github.com/RazrFalcon/memmap2-rs |
| `memoffset` | `0.9.1` | `MIT` | https://github.com/Gilnaa/memoffset |
| `mime` | `0.3.18` | `MIT OR Apache-2.0` | https://github.com/hyperium/mime |
| `miniz_oxide` | `0.8.9` | `MIT OR Zlib OR Apache-2.0` | https://github.com/Frommi/miniz_oxide/tree/master/miniz_oxide |
| `miniz_oxide` | `0.9.1` | `MIT OR Zlib OR Apache-2.0` | https://github.com/Frommi/miniz_oxide/tree/master/miniz_oxide |
| `mio` | `1.2.6` | `MIT` | https://github.com/tokio-rs/mio |
| `moxcms` | `0.8.2` | `BSD-3-Clause OR Apache-2.0` | https://github.com/awxkee/moxcms.git |
| `muda` | `0.22.3` | `Apache-2.0 OR MIT` | https://github.com/tauri-apps/muda |
| `multiversion` | `0.8.1` | `MIT OR Apache-2.0` | https://github.com/calebzulawski/multiversion |
| `naga` | `24.0.0` | `MIT OR Apache-2.0` | https://github.com/gfx-rs/wgpu/tree/trunk/naga |
| `nalgebra` | `0.33.3` | `Apache-2.0` | https://github.com/dimforge/nalgebra |
| `new_debug_unreachable` | `1.0.6` | `MIT` | https://github.com/mbrubeck/rust-debug-unreachable |
| `no_std_io2` | `0.9.4` | `Apache-2.0 OR MIT` | https://github.com/wcampbell0x2a/no-std-io2 |
| `num` | `0.4.3` | `MIT OR Apache-2.0` | https://github.com/rust-num/num |
| `num-bigint` | `0.4.8` | `MIT OR Apache-2.0` | https://github.com/rust-num/num-bigint |
| `num-complex` | `0.4.6` | `MIT OR Apache-2.0` | https://github.com/rust-num/num-complex |
| `num-conv` | `0.2.2` | `MIT OR Apache-2.0` | https://github.com/jhpratt/num-conv |
| `num-integer` | `0.1.47` | `MIT OR Apache-2.0` | https://github.com/rust-num/num-integer |
| `num-iter` | `0.1.46` | `MIT OR Apache-2.0` | https://github.com/rust-num/num-iter |
| `num-rational` | `0.4.2` | `MIT OR Apache-2.0` | https://github.com/rust-num/num-rational |
| `num-traits` | `0.2.19` | `MIT OR Apache-2.0` | https://github.com/rust-num/num-traits |
| `num_enum` | `0.7.7` | `BSD-3-Clause OR MIT OR Apache-2.0` | https://github.com/illicitonion/num_enum |
| `object` | `0.40.0` | `Apache-2.0 OR MIT` | https://github.com/gimli-rs/object |
| `once_cell` | `1.21.4` | `MIT OR Apache-2.0` | https://github.com/matklad/once_cell |
| `open` | `5.4.5` | `MIT` | https://github.com/Byron/open-rs |
| `option-ext` | `0.2.0` | `MPL-2.0` | https://github.com/soc/option-ext.git |
| `ordered-float` | `4.6.0` | `MIT` | https://github.com/reem/rust-ordered-float |
| `ordered-stream` | `0.2.1` | `MIT OR Apache-2.0` | https://github.com/z-galaxy/ordered-stream |
| `pango` | `0.22.9` | `MIT` | https://github.com/gtk-rs/gtk-rs-core |
| `pango-sys` | `0.22.11` | `MIT` | https://github.com/gtk-rs/gtk-rs-core |
| `parking` | `2.2.1` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/parking |
| `parking_lot` | `0.12.5` | `MIT OR Apache-2.0` | https://github.com/Amanieu/parking_lot |
| `parking_lot_core` | `0.9.12` | `MIT OR Apache-2.0` | https://github.com/Amanieu/parking_lot |
| `paste` | `1.0.15` | `MIT OR Apache-2.0` | https://github.com/dtolnay/paste |
| `percent-encoding` | `2.3.2` | `MIT OR Apache-2.0` | https://github.com/servo/rust-url/ |
| `phf` | `0.14.0` | `MIT` | https://github.com/rust-phf/rust-phf |
| `phf_shared` | `0.14.0` | `MIT` | https://github.com/rust-phf/rust-phf |
| `pin-project-lite` | `0.2.19` | `Apache-2.0 OR MIT` | https://github.com/taiki-e/pin-project-lite |
| `piper` | `0.2.5` | `MIT OR Apache-2.0` | https://github.com/smol-rs/piper |
| `plist` | `1.11.0` | `MIT` | https://github.com/ebarnard/rust-plist/ |
| `png` | `0.17.16` | `MIT OR Apache-2.0` | https://github.com/image-rs/image-png |
| `png` | `0.18.1` | `MIT OR Apache-2.0` | https://github.com/image-rs/image-png |
| `polling` | `3.12.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/polling |
| `pollster` | `0.4.0` | `Apache-2.0/MIT` | https://github.com/zesterer/pollster |
| `potential_utf` | `0.1.6` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `powerfmt` | `0.2.1` | `MIT OR Apache-2.0` | https://github.com/jhpratt/powerfmt |
| `precomputed-hash` | `0.1.1` | `MIT` | https://github.com/emilio/precomputed-hash |
| `primal-check` | `0.3.4` | `MIT OR Apache-2.0` | https://github.com/huonw/primal |
| `proc-macro-crate` | `3.5.0` | `MIT OR Apache-2.0` | https://github.com/bkchr/proc-macro-crate |
| `proc-macro2` | `1.0.113` | `MIT OR Apache-2.0` | https://github.com/dtolnay/proc-macro2 |
| `profiling` | `1.0.18` | `MIT OR Apache-2.0` | https://github.com/aclysma/profiling |
| `pxfm` | `0.2.5` | `BSD-3-Clause OR Apache-2.0` | https://github.com/awxkee/pxfm |
| `quick-error` | `2.0.1` | `MIT/Apache-2.0` | http://github.com/tailhook/quick-error |
| `quick-xml` | `0.42.0` | `MIT` | https://github.com/tafia/quick-xml |
| `quote` | `1.0.47` | `MIT OR Apache-2.0` | https://github.com/dtolnay/quote |
| `raw-window-handle` | `0.6.2` | `MIT OR Apache-2.0 OR Zlib` | https://github.com/rust-windowing/raw-window-handle |
| `rawler` | `0.8.0` | `LGPL-2.1` | https://github.com/dnglab/dnglab |
| `rawpointer` | `0.2.1` | `MIT/Apache-2.0` | https://github.com/bluss/rawpointer/ |
| `rayon` | `1.12.0` | `MIT OR Apache-2.0` | https://github.com/rayon-rs/rayon |
| `rayon-core` | `1.13.0` | `MIT OR Apache-2.0` | https://github.com/rayon-rs/rayon |
| `regex` | `1.13.2` | `MIT OR Apache-2.0` | https://github.com/rust-lang/regex |
| `regex-automata` | `0.4.19` | `MIT OR Apache-2.0` | https://github.com/rust-lang/regex |
| `regex-syntax` | `0.8.12` | `MIT OR Apache-2.0` | https://github.com/rust-lang/regex |
| `renderdoc-sys` | `1.1.0` | `MIT OR Apache-2.0` | https://github.com/ebkalderon/renderdoc-rs |
| `rfd` | `0.18.0` | `MIT` | https://github.com/PolyMeilex/rfd |
| `rle-decode-fast` | `1.0.3` | `MIT OR Apache-2.0` | https://github.com/WanzenBug/rle-decode-helper |
| `rustc-demangle` | `0.1.28` | `MIT/Apache-2.0` | https://github.com/rust-lang/rustc-demangle |
| `rustc-hash` | `1.1.0` | `Apache-2.0/MIT` | https://github.com/rust-lang-nursery/rustc-hash |
| `rustc-hash` | `2.1.5` | `Apache-2.0 OR MIT` | https://github.com/rust-lang/rustc-hash |
| `rustfft` | `6.4.1` | `MIT OR Apache-2.0` | https://github.com/ejmahler/RustFFT |
| `rustix` | `1.1.7` | `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` | https://github.com/bytecodealliance/rustix |
| `rustversion` | `1.0.23` | `MIT OR Apache-2.0` | https://github.com/dtolnay/rustversion |
| `safe_arch` | `0.7.4` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/Lokathor/safe_arch |
| `same-file` | `1.0.6` | `Unlicense/MIT` | https://github.com/BurntSushi/same-file |
| `schemars` | `0.8.22` | `MIT` | https://github.com/GREsau/schemars |
| `scopeguard` | `1.2.0` | `MIT OR Apache-2.0` | https://github.com/bluss/scopeguard |
| `selectors` | `0.41.0` | `MPL-2.0` | https://github.com/servo/stylo |
| `semver` | `1.0.28` | `MIT OR Apache-2.0` | https://github.com/dtolnay/semver |
| `serde` | `1.0.230` | `MIT OR Apache-2.0` | https://github.com/serde-rs/serde |
| `serde-untagged` | `0.1.9` | `MIT OR Apache-2.0` | https://github.com/dtolnay/serde-untagged |
| `serde_core` | `1.0.230` | `MIT OR Apache-2.0` | https://github.com/serde-rs/serde |
| `serde_json` | `1.0.157` | `MIT OR Apache-2.0` | https://github.com/serde-rs/json |
| `serde_repr` | `0.1.21` | `MIT OR Apache-2.0` | https://github.com/dtolnay/serde-repr |
| `serde_spanned` | `0.6.9` | `MIT OR Apache-2.0` | https://github.com/toml-rs/toml |
| `serde_spanned` | `1.1.3` | `MIT OR Apache-2.0` | https://github.com/toml-rs/toml |
| `serde_with` | `3.25.0` | `MIT OR Apache-2.0` | https://github.com/jonasbb/serde_with/ |
| `serde_with_macros` | `3.25.0` | `MIT OR Apache-2.0` | https://github.com/jonasbb/serde_with/ |
| `serialize-to-javascript` | `0.1.2` | `MIT OR Apache-2.0` | https://github.com/chippers/serialize-to-javascript |
| `servo_arc` | `0.5.0` | `MIT OR Apache-2.0` | https://github.com/servo/stylo |
| `signal-hook-registry` | `1.4.9` | `MIT OR Apache-2.0` | https://github.com/vorner/signal-hook |
| `simba` | `0.9.1` | `Apache-2.0` | https://github.com/dimforge/simba |
| `simd-adler32` | `0.3.10` | `MIT` | https://github.com/mcountryman/simd-adler32 |
| `siphasher` | `1.0.6` | `MIT OR Apache-2.0` | https://github.com/jedisct1/rust-siphash |
| `sirocco` | `0.4.3` | `MIT OR Apache-2.0` | https://github.com/srijs/sirocco |
| `slab` | `0.4.12` | `MIT` | https://github.com/tokio-rs/slab |
| `smallvec` | `1.16.7` | `MIT OR Apache-2.0` | https://github.com/smallvec/smallvec |
| `socket2` | `0.6.7` | `MIT OR Apache-2.0` | https://github.com/rust-lang/socket2 |
| `soup3` | `0.9.0` | `MIT` | https://gitlab.gnome.org/World/Rust/soup3-rs |
| `soup3-sys` | `0.9.0` | `MIT` | https://gitlab.gnome.org/World/Rust/soup3-rs |
| `spirv` | `0.3.0+sdk-1.3.268.0` | `Apache-2.0` | https://github.com/gfx-rs/rspirv |
| `stable_deref_trait` | `1.2.1` | `MIT OR Apache-2.0` | https://github.com/storyyeller/stable_deref_trait |
| `static_assertions` | `1.1.0` | `MIT OR Apache-2.0` | https://github.com/nvzqz/static-assertions-rs |
| `strength_reduce` | `0.2.4` | `MIT OR Apache-2.0` | http://github.com/ejmahler/strength_reduce |
| `string_cache` | `0.11.0` | `MIT OR Apache-2.0` | https://github.com/servo/string-cache |
| `strsim` | `0.11.1` | `MIT` | https://github.com/rapidfuzz/strsim-rs |
| `strum` | `0.26.3` | `MIT` | https://github.com/Peternator7/strum |
| `syn` | `2.0.119` | `MIT OR Apache-2.0` | https://github.com/dtolnay/syn |
| `syn` | `3.0.12` | `MIT OR Apache-2.0` | https://github.com/dtolnay/syn |
| `synstructure` | `0.14.0` | `MIT` | https://github.com/mystor/synstructure |
| `tao` | `0.38.0` | `Apache-2.0` | https://github.com/tauri-apps/tao |
| `target-features` | `0.1.6` | `MIT OR Apache-2.0` | https://github.com/calebzulawski/target-features |
| `tauri` | `2.13.1` | `Apache-2.0 OR MIT` | https://github.com/tauri-apps/tauri |
| `tauri-plugin-dialog` | `2.9.0` | `Apache-2.0 OR MIT` | https://github.com/tauri-apps/plugins-workspace |
| `tauri-plugin-fs` | `2.8.0` | `Apache-2.0 OR MIT` | https://github.com/tauri-apps/plugins-workspace |
| `tauri-plugin-opener` | `2.7.3` | `Apache-2.0 OR MIT` | https://github.com/tauri-apps/plugins-workspace |
| `tauri-plugin-single-instance` | `2.5.5` | `Apache-2.0 OR MIT` | https://github.com/tauri-apps/plugins-workspace |
| `tauri-runtime` | `2.13.1` | `Apache-2.0 OR MIT` | https://github.com/tauri-apps/tauri |
| `tauri-runtime-wry` | `2.14.0` | `Apache-2.0 OR MIT` | https://github.com/tauri-apps/tauri |
| `tauri-utils` | `2.11.1` | `Apache-2.0 OR MIT` | https://github.com/tauri-apps/tauri |
| `tendril` | `0.5.1` | `MIT OR Apache-2.0` | https://github.com/servo/html5ever |
| `termcolor` | `1.4.1` | `Unlicense OR MIT` | https://github.com/BurntSushi/termcolor |
| `thiserror` | `2.0.27` | `MIT OR Apache-2.0` | https://github.com/dtolnay/thiserror |
| `tiff` | `0.10.3` | `MIT` | https://github.com/image-rs/image-tiff |
| `tiff` | `0.11.3` | `MIT` | https://github.com/image-rs/image-tiff |
| `time` | `0.3.55` | `MIT OR Apache-2.0` | https://github.com/time-rs/time |
| `time-core` | `0.1.9` | `MIT OR Apache-2.0` | https://github.com/time-rs/time |
| `tinystr` | `0.8.5` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `tokio` | `1.55.1` | `MIT` | https://github.com/tokio-rs/tokio |
| `toml` | `0.8.23` | `MIT OR Apache-2.0` | https://github.com/toml-rs/toml |
| `toml` | `1.2.3+spec-1.1.0` | `MIT OR Apache-2.0` | https://github.com/toml-rs/toml |
| `toml_datetime` | `0.6.11` | `MIT OR Apache-2.0` | https://github.com/toml-rs/toml |
| `toml_datetime` | `1.1.3+spec-1.1.0` | `MIT OR Apache-2.0` | https://github.com/toml-rs/toml |
| `toml_edit` | `0.22.27` | `MIT OR Apache-2.0` | https://github.com/toml-rs/toml |
| `toml_edit` | `0.25.22+spec-1.1.0` | `MIT OR Apache-2.0` | https://github.com/toml-rs/toml |
| `toml_parser` | `1.1.7+spec-1.1.0` | `MIT OR Apache-2.0` | https://github.com/toml-rs/toml |
| `toml_write` | `0.1.2` | `MIT OR Apache-2.0` | https://github.com/toml-rs/toml |
| `toml_writer` | `1.2.0+spec-1.1.0` | `MIT OR Apache-2.0` | https://github.com/toml-rs/toml |
| `tracing` | `0.1.45` | `MIT` | https://github.com/tokio-rs/tracing |
| `tracing-attributes` | `0.1.32` | `MIT` | https://github.com/tokio-rs/tracing |
| `tracing-core` | `0.1.37` | `MIT` | https://github.com/tokio-rs/tracing |
| `transpose` | `0.2.3` | `MIT OR Apache-2.0` | https://github.com/ejmahler/transpose |
| `tray-icon` | `0.27.0` | `MIT OR Apache-2.0` | https://github.com/tauri-apps/tray-icon |
| `typeid` | `1.0.3` | `MIT OR Apache-2.0` | https://github.com/dtolnay/typeid |
| `typenum` | `1.20.1` | `MIT OR Apache-2.0` | https://github.com/paholg/typenum |
| `unicode-ident` | `1.0.27` | `(MIT OR Apache-2.0) AND Unicode-3.0` | https://github.com/dtolnay/unicode-ident |
| `unicode-width` | `0.1.14` | `MIT OR Apache-2.0` | https://github.com/unicode-rs/unicode-width |
| `unicode-xid` | `0.2.6` | `MIT OR Apache-2.0` | https://github.com/unicode-rs/unicode-xid |
| `url` | `2.5.9` | `MIT OR Apache-2.0` | https://github.com/servo/rust-url |
| `urlpattern` | `0.6.0` | `MIT` | https://github.com/denoland/rust-urlpattern |
| `utf8_iter` | `1.1.0` | `Apache-2.0 OR MIT` | https://github.com/hsivonen/utf8_iter |
| `utf_types` | `1.0.0` | `Apache-2.0 OR MIT` | https://github.com/hsivonen/utf_types |
| `uuid` | `1.30.0` | `Apache-2.0 OR MIT` | https://github.com/uuid-rs/uuid |
| `walkdir` | `2.5.1` | `Unlicense/MIT` | https://github.com/BurntSushi/walkdir |
| `web-time` | `1.1.0` | `MIT OR Apache-2.0` | https://github.com/daxpedda/web-time |
| `web_atoms` | `0.3.0` | `MIT OR Apache-2.0` | https://github.com/servo/html5ever |
| `webkit2gtk` | `3.1.0` | `MIT` | https://github.com/tauri-apps/webkit2gtk-rs |
| `webkit2gtk-sys` | `3.1.0` | `MIT` | https://github.com/tauri-apps/webkit2gtk-rs |
| `weezl` | `0.1.12` | `MIT OR Apache-2.0` | https://github.com/image-rs/weezl |
| `wgpu` | `24.0.5` | `MIT OR Apache-2.0` | https://github.com/gfx-rs/wgpu |
| `wgpu-core` | `24.0.5` | `MIT OR Apache-2.0` | https://github.com/gfx-rs/wgpu |
| `wgpu-hal` | `24.0.4` | `MIT OR Apache-2.0` | https://github.com/gfx-rs/wgpu |
| `wgpu-types` | `24.0.0` | `MIT OR Apache-2.0` | https://github.com/gfx-rs/wgpu |
| `wide` | `0.7.33` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/Lokathor/wide |
| `winnow` | `0.7.15` | `MIT` | https://github.com/winnow-rs/winnow |
| `winnow` | `1.0.5` | `MIT` | https://github.com/winnow-rs/winnow |
| `writeable` | `0.6.4` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `wry` | `0.58.2` | `Apache-2.0 OR MIT` | https://github.com/tauri-apps/wry |
| `x11` | `2.21.0` | `MIT` | https://github.com/AltF02/x11-rs.git |
| `x11-dl` | `2.21.0` | `MIT` | https://github.com/AltF02/x11-rs.git |
| `yoke` | `0.8.4` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `yoke-derive` | `0.8.4` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `zbus` | `5.19.1` | `MIT` | https://github.com/z-galaxy/zbus/ |
| `zbus_macros` | `5.19.1` | `MIT` | https://github.com/z-galaxy/zbus/ |
| `zbus_names` | `4.3.5` | `MIT` | https://github.com/z-galaxy/zbus/ |
| `zcheapstr` | `1.4.0` | `MIT` | https://github.com/z-galaxy/zcheapstr/ |
| `zerocopy` | `0.8.66` | `BSD-2-Clause OR Apache-2.0 OR MIT` | https://github.com/google/zerocopy |
| `zerocopy-derive` | `0.8.66` | `BSD-2-Clause OR Apache-2.0 OR MIT` | https://github.com/google/zerocopy |
| `zerofrom` | `0.1.8` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `zerofrom-derive` | `0.1.8` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `zerotrie` | `0.2.5` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `zerovec` | `0.11.9` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `zerovec-derive` | `0.11.7` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `zlib-rs` | `0.6.10` | `Zlib` | https://github.com/trifectatechfoundation/zlib-rs |
| `zmij` | `1.0.23` | `MIT` | https://github.com/dtolnay/zmij |
| `zune-core` | `0.5.6` | `MIT OR Apache-2.0 OR Zlib` | https://github.com/etemesi254/zune-image |
| `zune-jpeg` | `0.5.19` | `MIT OR Apache-2.0 OR Zlib` | https://github.com/etemesi254/zune-image/tree/dev/crates/zune-jpeg |
| `zvariant` | `5.15.1` | `MIT` | https://github.com/z-galaxy/zbus/ |
| `zvariant_derive` | `5.15.1` | `MIT` | https://github.com/z-galaxy/zbus/ |
| `zvariant_utils` | `4.2.0` | `MIT` | https://github.com/z-galaxy/zbus/ |

---

## 4. Runtime Frontend Dependencies

| Package | Version | Licence |
| --- | --- | --- |
| `@tauri-apps/api` | `2.13.0` | `Apache-2.0 OR MIT` |
| `@tauri-apps/plugin-dialog` | `2.9.0` | `MIT OR Apache-2.0` |
| `@tauri-apps/plugin-opener` | `2.7.3` | `MIT OR Apache-2.0` |
| `js-tokens` | `4.0.0` | `MIT` |
| `loose-envify` | `1.4.0` | `MIT` |
| `react` | `18.3.1` | `MIT` |
| `react-dom` | `18.3.1` | `MIT` |
| `scheduler` | `0.23.2` | `MIT` |
