//! Clean-room SIXEL encoder using quantette for high-quality color quantization.
//!
//! This encoder uses the quantette library (MIT/Apache licensed) for optimal
//! color palette generation and dithering, then encodes the result to SIXEL format.

use crate::{BackgroundMode, PixelAspectRatio, Result, SixelError, SIXEL_REPEAT_MAX};
use quantette::{
    color_map::{IndexedColorMap, NearestNeighborColorMap},
    color_space::{oklab_to_srgb8, srgb8_to_oklab},
    deps::palette::{Oklab, Srgb},
    dither::FloydSteinberg,
    ImageRef, PaletteSize, Pipeline,
};

// Re-export QuantizeMethod for public API
pub use quantette::QuantizeMethod;

/// Color type for palette entries (RGB).
#[derive(Clone, Copy, Debug)]
struct Rgb {
    r: u8,
    g: u8,
    b: u8,
}

/// A compact 1-bit-per-element mask backed by `u64` words.
///
/// Uses 1/8 the memory of a `Vec<bool>`, which improves cache behavior in the
/// per-color band-encoding loop that re-reads the opacity mask many times.
#[derive(Clone, Debug)]
struct BitMask {
    words: Vec<u64>,
}

impl BitMask {
    /// Create a mask with `len` bits, all cleared.
    fn zeros(len: usize) -> Self {
        Self {
            words: vec![0; len.div_ceil(64)],
        }
    }

    /// Set the bit at `index` to 1.
    #[inline]
    fn set(&mut self, index: usize) {
        self.words[index >> 6] |= 1u64 << (index & 63);
    }

    /// Return whether the bit at `index` is set.
    #[inline]
    fn get(&self, index: usize) -> bool {
        (self.words[index >> 6] >> (index & 63)) & 1 != 0
    }
}

/// Options for the quantette-based SIXEL encoder.
#[derive(Clone, Debug)]
pub struct EncodeOptions {
    /// Maximum number of colors in the palette (2-256).
    /// Fewer colors = smaller SIXEL output but less accurate colors.
    pub max_colors: u16,

    /// Floyd-Steinberg error diffusion strength (0.0-1.0).
    ///
    /// Controls how much quantization error is spread to neighboring pixels:
    /// - **0.875**: Default (7/8), best for photographs with smooth gradients
    /// - **0.5**: Reduced dithering, less noise, good for graphics
    /// - **0.0**: No dithering, sharp edges but may show color banding
    ///
    /// Higher values produce smoother gradients but may introduce noise.
    /// Lower values preserve sharp edges but may show color banding.
    /// Values are clamped to the range 0.0-1.0.
    pub diffusion: f32,

    /// Color quantization method.
    ///
    /// Available methods:
    /// - [`QuantizeMethod::Wu`]: Wu's color quantizer (default, fast and high quality)
    /// - [`QuantizeMethod::Kmeans`]: K-means clustering (slower but may be more accurate)
    ///
    /// For most use cases, Wu's method provides excellent results.
    pub quantize_method: QuantizeMethod,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            max_colors: 256,
            diffusion: FloydSteinberg::DEFAULT_ERROR_DIFFUSION,
            quantize_method: QuantizeMethod::Wu,
        }
    }
}

/// Encode RGBA image data into a SIXEL string using quantette.
///
/// # Arguments
/// * `rgba` - Raw RGBA pixel data (4 bytes per pixel: R, G, B, A)
/// * `width` - Image width in pixels
/// * `height` - Image height in pixels
/// * `opts` - Encoding options
///
/// # Returns
/// A SIXEL-encoded string that can be displayed on compatible terminals.
/// Pixels with alpha < 128 are transparent and preserved using SIXEL's P2=1 mode.
/// Their RGB values do not affect the palette or error diffusion.
///
/// # Example
/// ```ignore
/// use icy_sixel::{SixelImage, EncodeOptions};
///
/// let rgba = vec![255u8, 0, 0, 255, 0, 255, 0, 255]; // 2 pixels: red, green
/// let image = SixelImage::from_rgba(rgba, 2, 1);
/// let sixel = image.encode_with(&EncodeOptions::default())?;
/// println!("{}", sixel);
/// ```
#[must_use = "this returns the encoded SIXEL string"]
pub fn sixel_encode(rgba: &[u8], width: usize, height: usize, opts: &EncodeOptions) -> Result<String> {
    sixel_encode_impl(rgba, width, height, opts, PixelAspectRatio::default(), BackgroundMode::default())
}

pub(crate) fn sixel_encode_impl(
    rgba: &[u8],
    width: usize,
    height: usize,
    opts: &EncodeOptions,
    pixel_aspect_ratio: PixelAspectRatio,
    background_mode: BackgroundMode,
) -> Result<String> {
    let image = IndexedImage::quantize(rgba, width, height, opts)?;
    image.encode_region(0, 0, width, height, pixel_aspect_ratio, background_mode)
}

/// A quantized image: a palette of at most 256 colors plus one palette index per pixel, and a
/// transparency mask.
///
/// Quantization (palette search and dithering) is the expensive part of SIXEL encoding. Doing it
/// once with [`IndexedImage::quantize`] allows cheaply encoding any number of sub-regions with
/// [`IndexedImage::encode_region`], for example to scroll or crop a large image without
/// re-quantizing it for every frame.
#[derive(Clone, Debug)]
pub struct IndexedImage {
    palette: Vec<Rgb>,
    indices: Vec<u8>,
    opacity_mask: BitMask,
    width: usize,
    height: usize,
}

impl IndexedImage {
    /// Quantize RGBA pixel data (4 bytes per pixel). Pixels with alpha below 128 are transparent.
    pub fn quantize(rgba: &[u8], width: usize, height: usize, opts: &EncodeOptions) -> Result<Self> {
        quantize_rgba(rgba, width, height, opts)
    }

    /// Width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Whether any pixel is transparent.
    pub fn has_transparency(&self) -> bool {
        (0..self.width * self.height).any(|i| !self.opacity_mask.get(i))
    }

    /// Encode the whole image as a SIXEL string.
    pub fn encode(&self) -> Result<String> {
        self.encode_region(0, 0, self.width, self.height, PixelAspectRatio::default(), BackgroundMode::default())
    }

    /// Encode the pixel rectangle at `x`, `y` with size `width` x `height` as a standalone SIXEL
    /// string, without quantizing again.
    ///
    /// The region does not have to be aligned to 6-pixel SIXEL bands, and it must lie within the
    /// image.
    pub fn encode_region(
        &self,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
        pixel_aspect_ratio: PixelAspectRatio,
        background_mode: BackgroundMode,
    ) -> Result<String> {
        let fits = |start: usize, len: usize, max: usize| start.checked_add(len).is_some_and(|end| end <= max);
        if width == 0 || height == 0 || !fits(x, width, self.width) || !fits(y, height, self.height) {
            return Err(SixelError::InvalidDimensions { width, height });
        }
        encode_indexed_to_sixel(
            &self.palette,
            &self.indices,
            &self.opacity_mask,
            self.width,
            Region { x, y, width, height },
            pixel_aspect_ratio,
            background_mode,
        )
    }
}

/// A pixel rectangle within an indexed image.
#[derive(Clone, Copy)]
struct Region {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

fn quantize_rgba(rgba: &[u8], width: usize, height: usize, opts: &EncodeOptions) -> Result<IndexedImage> {
    crate::validate_encode_dimensions(width, height)?;
    if width == 0 || height == 0 {
        return Err(SixelError::InvalidDimensions { width, height });
    }
    let expected = width.checked_mul(height).and_then(|v| v.checked_mul(4)).ok_or(SixelError::IntegerOverflow)?;
    if rgba.len() != expected {
        return Err(SixelError::BufferSizeMismatch { expected, actual: rgba.len() });
    }
    let image_width = u32::try_from(width).map_err(|_| SixelError::InvalidDimensions { width, height })?;
    let image_height = u32::try_from(height).map_err(|_| SixelError::InvalidDimensions { width, height })?;

    // Single pass over the RGBA buffer building both the transparency mask
    // (set bit = opaque) and the Srgb<u8> pixels used for quantization
    // (quantette uses palette crate types).
    let pixel_count = expected / 4;
    let mut opacity_mask = BitMask::zeros(pixel_count);
    let mut opaque_count = 0;
    let mut rgb_pixels: Vec<Srgb<u8>> = Vec::with_capacity(pixel_count);
    for (i, c) in rgba.as_chunks::<4>().0.iter().enumerate() {
        if c[3] >= 128 {
            opacity_mask.set(i);
            opaque_count += 1;
        }
        rgb_pixels.push(Srgb::new(c[0], c[1], c[2]));
    }

    // Set up quantette pipeline
    let max_colors = opts.max_colors.clamp(2, 256) as u8;
    let palette_size = PaletteSize::try_from(max_colors).unwrap_or(PaletteSize::MAX);

    // Create image reference for quantette
    let image = ImageRef::new(image_width, image_height, &rgb_pixels).map_err(|e| SixelError::Quantization(e.to_string()))?;

    // Use configured quantization method with diffusion-based dithering
    let diffusion = opts.diffusion.clamp(0.0, 1.0);
    let pipeline = Pipeline::new().palette_size(palette_size).quantize_method(opts.quantize_method.clone());

    if opaque_count != pixel_count {
        let (palette, indices) = quantize_transparent(&rgb_pixels, &opacity_mask, width, pipeline, diffusion)?;
        return Ok(IndexedImage { palette, indices, opacity_mask, width, height });
    }

    // Apply dithering based on diffusion setting
    let indexed_image = if diffusion <= 0.0 {
        // No dithering - sharp edges, may show banding
        pipeline.ditherer(None).input_image(image).output_srgb8_indexed_image()
    } else {
        // Use Floyd-Steinberg dithering with specified diffusion strength
        let ditherer = FloydSteinberg::with_error_diffusion(diffusion).unwrap_or_default();
        pipeline.ditherer(ditherer).input_image(image).output_srgb8_indexed_image()
    };

    // Extract palette and indices
    let palette: Vec<Rgb> = indexed_image
        .palette()
        .iter()
        .map(|c| Rgb {
            r: c.red,
            g: c.green,
            b: c.blue,
        })
        .collect();

    let indices: Vec<u8> = indexed_image.indices().to_vec();

    Ok(IndexedImage { palette, indices, opacity_mask, width, height })
}

/// Quantette has no alpha-mask support. Train its palette only on visible pixels,
/// then map the original layout without diffusing error through transparent pixels.
fn quantize_transparent(pixels: &[Srgb<u8>], opacity_mask: &BitMask, width: usize, pipeline: Pipeline, diffusion: f32) -> Result<(Vec<Rgb>, Vec<u8>)> {
    let opaque_pixels: Vec<_> = pixels
        .iter()
        .enumerate()
        .filter_map(|(i, &pixel)| opacity_mask.get(i).then_some(pixel))
        .collect();
    if opaque_pixels.is_empty() {
        // Raster attributes preserve the dimensions; no color or index is used.
        return Ok((Vec::new(), Vec::new()));
    }

    let palette = pipeline
        .input_slice(&opaque_pixels)
        .map_err(|e| SixelError::Quantization(e.to_string()))?
        .output_oklab_palette();
    drop(opaque_pixels);
    let color_map = NearestNeighborColorMap::new(palette);
    let colors = srgb8_to_oklab(pixels);
    let indices = map_visible_pixels(&colors, opacity_mask, width, &color_map, diffusion);
    let palette = oklab_to_srgb8(color_map.palette())
        .into_iter()
        .map(|c| Rgb {
            r: c.red,
            g: c.green,
            b: c.blue,
        })
        .collect();
    Ok((palette, indices))
}

/// Serpentine Floyd–Steinberg in Oklab, with transparent pixels acting as sinks
/// for incoming error. The palette and nearest-neighbor search come from quantette.
fn map_visible_pixels(colors: &[Oklab], opacity_mask: &BitMask, width: usize, color_map: &NearestNeighborColorMap<Oklab, f32, 3>, diffusion: f32) -> Vec<u8> {
    let mut indices = vec![0; colors.len()];
    if diffusion <= 0.0 {
        for (i, color) in colors.iter().enumerate() {
            if opacity_mask.get(i) {
                indices[i] = color_map.palette_index(color);
            }
        }
        return indices;
    }

    // Match the opaque pipeline's fallback for non-finite diffusion values.
    let diffusion = FloydSteinberg::with_error_diffusion(diffusion).unwrap_or_default().error_diffusion();
    let mut current = vec![[0.0; 3]; width + 2];
    let mut next = vec![[0.0; 3]; width + 2];
    for (y, row) in colors.chunks_exact(width).enumerate() {
        let left_to_right = y % 2 == 0;
        for step in 0..width {
            let x = if left_to_right { step } else { width - 1 - step };
            let i = y * width + x;
            if !opacity_mask.get(i) {
                continue;
            }
            let color = row[x];
            let adjusted = Oklab::new(color.l + current[x + 1][0], color.a + current[x + 1][1], color.b + current[x + 1][2]);
            let index = color_map.palette_index(&adjusted);
            indices[i] = index;
            let nearest = color_map.palette()[index];
            let error = [adjusted.l - nearest.l, adjusted.a - nearest.a, adjusted.b - nearest.b];
            let (forward, backward) = if left_to_right { (x + 2, x) } else { (x, x + 2) };
            for (channel, error) in error.into_iter().enumerate() {
                let error = error * diffusion / 16.0;
                current[forward][channel] += error * 7.0;
                next[backward][channel] += error * 3.0;
                next[x + 1][channel] += error * 5.0;
                next[forward][channel] += error;
            }
        }
        std::mem::swap(&mut current, &mut next);
        next.fill([0.0; 3]);
    }
    indices
}

/// Encode RGBA with default options.
#[inline]
#[deprecated(since = "0.5.0", note = "use SixelImage::from_rgba().encode() instead")]
#[must_use = "this returns the encoded SIXEL string"]
pub fn sixel_encode_default(rgba: &[u8], width: usize, height: usize) -> Result<String> {
    #[allow(deprecated)]
    sixel_encode(rgba, width, height, &EncodeOptions::default())
}

fn encode_indexed_to_sixel(
    palette: &[Rgb],
    indices: &[u8],
    opacity_mask: &BitMask,
    stride: usize,
    region: Region,
    aspect_ratio: PixelAspectRatio,
    background_mode: BackgroundMode,
) -> Result<String> {
    let Region { x: x0, y: top, width, height } = region;
    let mut out = String::new();

    // DCS introducer for SIXEL: ESC P p1 ; p2 ; p3 q
    // p1=aspect ratio, p2=background mode, p3=0 (grid size default)
    out.push_str("\x1bP");
    write_number(&mut out, aspect_ratio.to_p1_value() as usize);
    out.push(';');
    write_number(&mut out, background_mode.to_p2_value() as usize);
    out.push_str(";0q");

    // Set raster attributes: " Pan ; Pad ; Ph ; Pv
    // Pan:Pad is vertical:horizontal, so it mirrors the P1 macro parameter.
    // Emitting this is required for terminals and multiplexers (e.g. tmux) that
    // drop or rewrite P1 but forward the raster attributes.
    out.push('"');
    write_number(&mut out, aspect_ratio.pad() as usize);
    out.push(';');
    write_number(&mut out, aspect_ratio.pan() as usize);
    out.push(';');
    write_number(&mut out, width);
    out.push(';');
    write_number(&mut out, height);

    // Define palette in RGB percent (0-100)
    for (i, c) in palette.iter().enumerate() {
        // Round to the nearest percentage instead of introducing a dark bias.
        let r = (c.r as u32 * 100 + 127) / 255;
        let g = (c.g as u32 * 100 + 127) / 255;
        let b = (c.b as u32 * 100 + 127) / 255;
        out.push('#');
        write_number(&mut out, i);
        out.push(';');
        out.push('2');
        out.push(';');
        write_number(&mut out, r as usize);
        out.push(';');
        write_number(&mut out, g as usize);
        out.push(';');
        write_number(&mut out, b as usize);
    }

    let bands = height.div_ceil(6);
    let palette_len = palette.len();

    // Scratch buffer holding the 6-bit sixel value for every (color, column)
    // pair in the current band. Reused across bands; only the rows of colors
    // actually used in a band are cleared, so this stays cheap.
    let scratch_len = palette_len.checked_mul(width).ok_or(SixelError::IntegerOverflow)?;
    let mut sixels = vec![0u8; scratch_len];
    let mut colors_used = vec![false; palette_len];

    // The `-` (new line) that is owed to the next band that has something in it. A band after the
    // last one with colors gets none, since foot takes it as the start of one more band.
    let mut new_lines = 0usize;

    for band in 0..bands {
        let y0 = top + band * 6;
        let y_max = usize::min(y0 + 6, top + height);

        // Reset only the rows touched by the previous band.
        for (color_index, used) in colors_used.iter_mut().enumerate() {
            if *used {
                sixels[color_index * width..(color_index + 1) * width].fill(0);
                *used = false;
            }
        }

        // Single pass over the band: scatter each opaque pixel's bit into the
        // scratch buffer keyed by its color. This replaces the previous
        // O(colors x pixels) re-scan with a single O(pixels) pass.
        for y in y0..y_max {
            let bit = 1u8 << (y - y0);
            let row = y * stride + x0;
            for x in 0..width {
                let pixel_idx = row + x;
                if opacity_mask.get(pixel_idx) {
                    let color_index = indices[pixel_idx] as usize;
                    sixels[color_index * width + x] |= bit;
                    colors_used[color_index] = true;
                }
            }
        }

        // Emit each used color, run-length encoding consecutive identical sixels.
        let mut first_color = true;
        for color_index in 0..palette_len {
            if !colors_used[color_index] {
                continue; // Skip colors not used in this band
            }

            if first_color {
                first_color = false;
                // A `-` also returns to the start of the line.
                for _ in 0..new_lines {
                    out.push('-');
                }
                new_lines = 0;
            } else {
                // Carriage return to start of band for the next color overlay. Not after the
                // last color: foot takes a `$` at the very end like a trailing `-`.
                out.push('$');
            }

            // Select color map register
            out.push('#');
            write_number(&mut out, color_index);

            let row = &sixels[color_index * width..(color_index + 1) * width];
            let mut x = 0;
            while x < width {
                let bits = row[x];

                // Run-length encode consecutive identical sixel values
                let mut run_len = 1usize;
                while run_len < SIXEL_REPEAT_MAX && x + run_len < width && row[x + run_len] == bits {
                    run_len += 1;
                }

                // Write RLE or raw sixels
                if run_len > 3 {
                    out.push('!');
                    write_number(&mut out, run_len);
                    out.push((63 + bits) as char);
                } else {
                    let ch = (63 + bits) as char;
                    for _ in 0..run_len {
                        out.push(ch);
                    }
                }
                x += run_len;
            }
        }

        new_lines += 1;
    }

    // String terminator: ESC \
    out.push('\x1b');
    out.push('\\');

    Ok(out)
}

/// Fast number to string without allocation
#[inline]
fn write_number(out: &mut String, mut n: usize) {
    if n == 0 {
        out.push('0');
        return;
    }

    let mut buf = [0u8; 20];
    let mut i = buf.len();

    while n > 0 {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }

    out.push_str(unsafe { std::str::from_utf8_unchecked(&buf[i..]) });
}

#[cfg(test)]
mod tests {

    fn gradient(width: usize, height: usize) -> Vec<u8> {
        let mut rgba = Vec::new();
        for y in 0..height {
            for x in 0..width {
                rgba.extend([(x * 255 / width) as u8, (y * 255 / height) as u8, ((x + y) % 7 * 30) as u8, 255]);
            }
        }
        rgba
    }

    #[test]
    fn encode_whole_matches_sixel_encode() {
        let rgba = gradient(23, 19);
        let opts = EncodeOptions::default();
        let image = IndexedImage::quantize(&rgba, 23, 19, &opts).unwrap();
        assert_eq!(image.encode().unwrap(), sixel_encode(&rgba, 23, 19, &opts).unwrap());
    }

    #[test]
    fn encode_region_matches_the_pixels_of_the_whole() {
        use crate::sixel_decode;
        let (w, h) = (23, 19);
        let rgba = gradient(w, h);
        let image = IndexedImage::quantize(&rgba, w, h, &EncodeOptions::default()).unwrap();
        let whole = sixel_decode(image.encode().unwrap().as_bytes()).unwrap();

        // Not aligned to the 6-pixel bands, on either axis.
        let (rx, ry, rw, rh) = (5, 4, 11, 9);
        let region = image
            .encode_region(rx, ry, rw, rh, PixelAspectRatio::default(), BackgroundMode::default())
            .unwrap();
        let region = sixel_decode(region.as_bytes()).unwrap();
        // The decoder rounds the height up to whole bands.
        assert_eq!(region.width, rw);
        assert!(region.height >= rh);
        for y in 0..rh {
            for x in 0..rw {
                let a = ((ry + y) * w + rx + x) * 4;
                let b = (y * rw + x) * 4;
                assert_eq!(whole.pixels[a..a + 4], region.pixels[b..b + 4], "pixel {x},{y}");
            }
        }
    }

    #[test]
    fn encode_region_rejects_out_of_bounds() {
        let rgba = gradient(8, 8);
        let image = IndexedImage::quantize(&rgba, 8, 8, &EncodeOptions::default()).unwrap();
        let (par, bg) = (PixelAspectRatio::default(), BackgroundMode::default());
        assert!(image.encode_region(4, 0, 5, 8, par, bg).is_err());
        assert!(image.encode_region(0, 4, 8, 5, par, bg).is_err());
        assert!(image.encode_region(0, 0, 0, 8, par, bg).is_err());
    }
    use super::*;

    #[test]
    fn transparent_pixels_stop_error_diffusion() {
        let palette = quantette::PaletteBuf::new(vec![Oklab::new(0.0, 0.0, 0.0), Oklab::new(1.0, 0.0, 0.0)]).unwrap();
        let color_map = NearestNeighborColorMap::new(palette);
        // Horizontal, vertical and reverse-scan barriers, including an empty row.
        for (width, len, visible) in [(3, 3, [0, 2]), (1, 3, [0, 2]), (3, 6, [3, 5]), (3, 9, [1, 7])] {
            let colors = vec![Oklab::new(0.49, 0.0, 0.0); len];
            let mut mask = BitMask::zeros(len);
            for i in visible {
                mask.set(i);
            }
            let indices = map_visible_pixels(&colors, &mask, width, &color_map, 1.0);
            for i in visible {
                assert_eq!(indices[i], 0, "error must not cross transparent pixels");
            }
        }
    }

    #[test]
    fn masked_dithering_changes_visible_gradients() {
        let palette = quantette::PaletteBuf::new(vec![Oklab::new(0.0, 0.0, 0.0), Oklab::new(1.0, 0.0, 0.0)]).unwrap();
        let color_map = NearestNeighborColorMap::new(palette);
        let colors = vec![Oklab::new(0.49, 0.0, 0.0); 3];
        let mut mask = BitMask::zeros(3);
        mask.set(0);
        mask.set(1);
        assert_eq!(map_visible_pixels(&colors, &mask, 3, &color_map, 0.0), [0, 0, 0]);
        assert_eq!(map_visible_pixels(&colors, &mask, 3, &color_map, 1.0), [0, 1, 0]);
    }

    #[test]
    #[allow(deprecated)]
    fn test_encode_simple() {
        let rgba = vec![255u8, 0, 0, 255]; // 1x1 red pixel
        let result = sixel_encode(&rgba, 1, 1, &EncodeOptions::default());
        assert!(result.is_ok());
        let sixel = result.unwrap();
        assert!(sixel.starts_with("\x1bP9;1;0q\"1;1;1;1"));
        assert!(sixel.ends_with("\x1b\\"));
    }

    #[test]
    #[allow(deprecated)]
    fn test_encode_2x2() {
        let rgba = vec![
            255, 0, 0, 255, // red
            0, 255, 0, 255, // green
            0, 0, 255, 255, // blue
            255, 255, 0, 255, // yellow
        ];
        let result = sixel_encode(&rgba, 2, 2, &EncodeOptions::default());
        assert!(result.is_ok());
    }

    /// Foot takes a `-` after the last band as the start of one more band, and a `$` at the very
    /// end like it, which makes the image 6 pixels higher than it is. A `-` already returns to the
    /// start of the line, so there is no `$` before it either.
    #[test]
    #[allow(deprecated)]
    fn test_encode_has_no_new_line_or_return_after_the_last_band() {
        // 13 pixels are 3 bands, so 2 new lines between them. Two colors in each band.
        let mut rgba = Vec::new();
        for y in 0..13 {
            for x in 0..2 {
                rgba.extend_from_slice(if (x + y) % 2 == 0 { &[255, 0, 0, 255] } else { &[0, 0, 255, 255] });
            }
        }
        let sixel = sixel_encode(&rgba, 2, 13, &EncodeOptions::default()).unwrap();
        assert_eq!(sixel.matches('-').count(), 2);
        assert!(!sixel.contains("$-"), "{sixel:?}");
        assert!(sixel.contains('$'), "{sixel:?}");
        let body = sixel.strip_suffix("\x1b\\").unwrap();
        assert!(!body.ends_with(['$', '-']), "{sixel:?}");
    }

    /// Bands without anything in them after the last one that has something get no `-`.
    #[test]
    #[allow(deprecated)]
    fn test_encode_has_no_new_line_for_transparent_bands_at_the_end() {
        // 12 pixels are 2 bands, and the second one is transparent.
        let mut rgba = vec![0u8; 4 * 2 * 12];
        for pixel in rgba.chunks_exact_mut(4).take(2 * 6) {
            pixel.copy_from_slice(&[255, 0, 0, 255]);
        }
        let sixel = sixel_encode(&rgba, 2, 12, &EncodeOptions::default()).unwrap();
        assert_eq!(sixel.matches('-').count(), 0, "{sixel:?}");
        let body = sixel.strip_suffix("\x1b\\").unwrap();
        assert!(!body.ends_with(['$', '-']), "{sixel:?}");
    }

    //This test is a compatibility test, the P1 value needs to be 7-9 in order to have square pixels. If it is set to a different value
    //like 0 (default) then most terminals will do things correctly but the Windows Terminal will default to a non-square sixel making the
    //image print out with an incorrect aspect ratio.
    #[test]
    #[allow(deprecated)]
    fn test_encode_is_set_to_square_pixels() {
        let rgba = vec![
            255, 0, 0, 255, // red
            0, 0, 255, 255, // blue
        ];
        let sixel = sixel_encode(&rgba, 2, 1, &EncodeOptions::default()).unwrap();
        assert!(sixel.contains("\x1bP9;"));
        // Raster attributes must also state a 1:1 ratio: multiplexers such as tmux
        // rewrite P1 but pass the raster attributes through unchanged.
        assert!(sixel.contains("\"1;1;2;1"));
    }

    #[test]
    #[allow(deprecated)]
    fn test_invalid_dimensions() {
        let rgba = vec![0u8; 16];

        assert!(sixel_encode(&rgba, 0, 4, &EncodeOptions::default()).is_err());
        assert!(sixel_encode(&rgba, 4, 0, &EncodeOptions::default()).is_err());
        assert!(sixel_encode(&rgba, 10, 10, &EncodeOptions::default()).is_err());
    }
}
