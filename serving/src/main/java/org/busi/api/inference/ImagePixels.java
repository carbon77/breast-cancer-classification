package org.busi.api.inference;

import java.awt.color.ColorSpace;
import java.awt.image.BufferedImage;
import java.awt.image.IndexColorModel;

/** Упаковывает пиксели декодированного изображения в RGB и масштабирует их фильтрами, совместимыми с Pillow. */
public final class ImagePixels {
    private static final int PRECISION = 22;
    private static final int HALF = 1 << (PRECISION - 1);

    /** Веса фильтра с фиксированной точкой и индекс первого исходного отсчёта для выходного пикселя. */
    private record Kernel(int start, int[] weights) {}

    private ImagePixels() {}

    public static int[] rgb(BufferedImage image) {
        int width = image.getWidth();
        int height = image.getHeight();
        var raster = image.getRaster();
        var colors = image.getColorModel();
        if (colors instanceof IndexColorModel) {
            return image.getRGB(0, 0, width, height, null, 0, width);
        }
        if (colors.getColorSpace().getType() == ColorSpace.TYPE_GRAY) {
            int[] rgb = raster.getSamples(0, 0, width, height, 0, (int[]) null);
            int depth = raster.getSampleModel().getSampleSize(0);
            for (int i = 0; i < rgb.length; i++) {
                int gray = depth < 8 ? rgb[i] * 255 / ((1 << depth) - 1) : Math.min(rgb[i], 255);
                rgb[i] = gray * 0x010101;
            }
            return rgb;
        }
        return image.getRGB(0, 0, width, height, null, 0, width);
    }

    public static int[] bilinear(int[] pixels, int width, int height, int targetWidth, int targetHeight) {
        return resize(pixels, width, height, targetWidth, targetHeight, width, height, false);
    }

    public static int[] bicubic(int[] pixels, int width, int height, int targetWidth, int targetHeight) {
        // Pillow's thumbnail first averages integer blocks for reductions of at least fourfold.
        int factorX = Math.max(1, width / targetWidth / 2);
        int factorY = Math.max(1, height / targetHeight / 2);
        int reducedWidth = Math.ceilDiv(width, factorX);
        int reducedHeight = Math.ceilDiv(height, factorY);
        if (factorX > 1 || factorY > 1) {
            pixels = reduce(pixels, width, height, factorX, factorY, reducedWidth, reducedHeight);
        }
        return resize(
                pixels,
                reducedWidth,
                reducedHeight,
                targetWidth,
                targetHeight,
                (float) width / factorX,
                (float) height / factorY,
                true);
    }

    private static int[] resize(
            int[] pixels,
            int width,
            int height,
            int targetWidth,
            int targetHeight,
            double boxWidth,
            double boxHeight,
            boolean cubic) {
        // Pillow quantizes each separable pass to RGB bytes before starting the next pass.
        // For very narrow inputs, shrink the tall axis first to bound intermediate memory.
        if ((long) targetWidth * height > 2L * Math.max(pixels.length, (long) targetWidth * targetHeight)) {
            int[] reduced = vertical(pixels, width, height, targetHeight, boxHeight, cubic);
            return horizontal(reduced, width, targetHeight, targetWidth, boxWidth, cubic);
        }
        int[] resized = horizontal(pixels, width, height, targetWidth, boxWidth, cubic);
        return vertical(resized, targetWidth, height, targetHeight, boxHeight, cubic);
    }

    private static int[] horizontal(
            int[] pixels, int width, int height, int targetWidth, double boxWidth, boolean cubic) {
        if (width == targetWidth && width == boxWidth) {
            return pixels;
        }
        int[] resized = new int[Math.multiplyExact(targetWidth, height)];
        for (int x = 0; x < targetWidth; x++) {
            Kernel kernel = kernel(x, width, targetWidth, boxWidth, cubic);
            for (int y = 0; y < height; y++) {
                resized[y * targetWidth + x] = pixel(pixels, y * width + kernel.start(), 1, kernel.weights());
            }
        }
        return resized;
    }

    private static int[] vertical(
            int[] pixels, int width, int height, int targetHeight, double boxHeight, boolean cubic) {
        if (height == targetHeight && height == boxHeight) {
            return pixels;
        }
        int[] resized = new int[Math.multiplyExact(width, targetHeight)];
        for (int y = 0; y < targetHeight; y++) {
            Kernel kernel = kernel(y, height, targetHeight, boxHeight, cubic);
            for (int x = 0; x < width; x++) {
                resized[y * width + x] = pixel(pixels, kernel.start() * width + x, width, kernel.weights());
            }
        }
        return resized;
    }

    private static int[] reduce(
            int[] pixels, int width, int height, int factorX, int factorY, int reducedWidth, int reducedHeight) {
        int[] reduced = new int[Math.multiplyExact(reducedWidth, reducedHeight)];
        for (int row = 0; row < reducedHeight; row++) {
            int top = row * factorY;
            int bottom = Math.min(height, top + factorY);
            for (int column = 0; column < reducedWidth; column++) {
                int left = column * factorX;
                int right = Math.min(width, left + factorX);
                int area = (bottom - top) * (right - left);
                long red = area / 2;
                long green = area / 2;
                long blue = area / 2;
                for (int y = top; y < bottom; y++) {
                    for (int x = left; x < right; x++) {
                        int rgb = pixels[y * width + x];
                        red += (rgb >>> 16) & 255;
                        green += (rgb >>> 8) & 255;
                        blue += rgb & 255;
                    }
                }
                reduced[row * reducedWidth + column] =
                        ((int) (red / area) << 16) | ((int) (green / area) << 8) | (int) (blue / area);
            }
        }
        return reduced;
    }

    private static Kernel kernel(int position, int source, int target, double box, boolean cubic) {
        double scale = box / target;
        double filterScale = Math.max(1, scale);
        double radius = (cubic ? 2 : 1) * filterScale;
        double center = (position + 0.5) * scale;
        int first = Math.max(0, (int) (center - radius + 0.5));
        int end = Math.min(source, (int) (center + radius + 0.5));
        double[] weights = new double[end - first];
        double total = 0;
        for (int i = 0; i < weights.length; i++) {
            double distance = Math.abs((i + first - center + 0.5) / filterScale);
            weights[i] = cubic ? bicubicWeight(distance) : Math.max(0, 1 - distance);
            total += weights[i];
        }
        int[] fixed = new int[weights.length];
        for (int i = 0; i < fixed.length; i++) {
            double scaled = weights[i] / total * (1 << PRECISION);
            fixed[i] = (int) (scaled + Math.copySign(0.5, scaled));
        }
        return new Kernel(first, fixed);
    }

    private static double bicubicWeight(double x) {
        if (x < 1) {
            return ((1.5 * x - 2.5) * x * x) + 1;
        }
        if (x < 2) {
            return (((-0.5 * x + 2.5) * x - 4) * x) + 2;
        }
        return 0;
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
