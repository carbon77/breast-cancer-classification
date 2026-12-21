package org.busi.api.service;

import java.awt.color.ColorSpace;
import java.awt.image.BufferedImage;
import java.awt.image.IndexColorModel;

/** Упаковывает пиксели в RGB и масштабирует их билинейным фильтром, совместимым с Pillow. */
public final class ImagePixels {
    private static final int PRECISION = 22;
    private static final int HALF = 1 << (PRECISION - 1);

    /** Веса фильтра с фиксированной точкой и индекс первого исходного отсчёта для выходного пикселя. */
    private record Kernel(int start, int[] weights) {}

    private ImagePixels() {}

    public static int[] rgb(BufferedImage image) {
        return rgb(image, null);
    }

    static int[] rgb(BufferedImage image, int[] pixels) {
        int width = image.getWidth();
        int height = image.getHeight();
        var raster = image.getRaster();
        var colors = image.getColorModel();
        if (colors instanceof IndexColorModel || colors.getColorSpace().getType() != ColorSpace.TYPE_GRAY) {
            return image.getRGB(0, 0, width, height, pixels, 0, width);
        }
        int[] rgb = raster.getSamples(0, 0, width, height, 0, pixels);
        int depth = raster.getSampleModel().getSampleSize(0);
        for (int i = 0; i < width * height; i++) {
            int gray = depth < 8 ? rgb[i] * 255 / ((1 << depth) - 1) : Math.min(rgb[i], 255);
            rgb[i] = gray * 0x010101;
        }
        return rgb;
    }

    public static int[] bilinear(int[] pixels, int width, int height, int targetWidth, int targetHeight) {
        // Pillow quantizes each separable pass to RGB bytes before starting the next pass.
        // For very narrow inputs, shrink the tall axis first to bound intermediate memory.
        if ((long) targetWidth * height > 2L * Math.max(pixels.length, (long) targetWidth * targetHeight)) {
            int[] reduced = vertical(pixels, width, height, targetHeight);
            return horizontal(reduced, width, targetHeight, targetWidth);
        }
        int[] resized = horizontal(pixels, width, height, targetWidth);
        return vertical(resized, targetWidth, height, targetHeight);
    }

    private static int[] horizontal(int[] pixels, int width, int height, int targetWidth) {
        if (width == targetWidth) {
            return pixels;
        }
        int[] resized = new int[Math.multiplyExact(targetWidth, height)];
        for (int x = 0; x < targetWidth; x++) {
            Kernel kernel = kernel(x, width, targetWidth);
            for (int y = 0; y < height; y++) {
                resized[y * targetWidth + x] = pixel(pixels, y * width + kernel.start(), 1, kernel.weights());
            }
        }
        return resized;
    }

    private static int[] vertical(int[] pixels, int width, int height, int targetHeight) {
        if (height == targetHeight) {
            return pixels;
        }
        int[] resized = new int[Math.multiplyExact(width, targetHeight)];
        for (int y = 0; y < targetHeight; y++) {
            Kernel kernel = kernel(y, height, targetHeight);
            for (int x = 0; x < width; x++) {
                resized[y * width + x] = pixel(pixels, kernel.start() * width + x, width, kernel.weights());
            }
        }
        return resized;
    }

    private static Kernel kernel(int position, int source, int target) {
        double scale = (double) source / target;
        double filterScale = Math.max(1, scale);
        double center = (position + 0.5) * scale;
        int first = Math.max(0, (int) (center - filterScale + 0.5));
        int end = Math.min(source, (int) (center + filterScale + 0.5));
        double[] weights = new double[end - first];
        double total = 0;
        for (int i = 0; i < weights.length; i++) {
            double distance = Math.abs((i + first - center + 0.5) / filterScale);
            weights[i] = Math.max(0, 1 - distance);
            total += weights[i];
        }
        int[] fixed = new int[weights.length];
        for (int i = 0; i < fixed.length; i++) {
            double scaled = weights[i] / total * (1 << PRECISION);
            fixed[i] = (int) (scaled + Math.copySign(0.5, scaled));
        }
        return new Kernel(first, fixed);
    }

    private static int pixel(int[] pixels, int offset, int stride, int[] weights) {
        int red = HALF;
        int green = HALF;
        int blue = HALF;
        for (int weight : weights) {
            int rgb = pixels[offset];
            red += ((rgb >>> 16) & 255) * weight;
            green += ((rgb >>> 8) & 255) * weight;
            blue += (rgb & 255) * weight;
            offset += stride;
        }
        return (Math.clamp(red >> PRECISION, 0, 255) << 16)
                | (Math.clamp(green >> PRECISION, 0, 255) << 8)
                | Math.clamp(blue >> PRECISION, 0, 255);
    }
}
