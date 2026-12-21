package org.busi.api.service;

import static org.assertj.core.api.Assertions.assertThat;

import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.util.Base64;
import javax.imageio.ImageIO;
import org.junit.jupiter.api.Test;

public class HeatmapRenderingTest {
    @Test
    public void downsizesLandscapePreviewAndPreservesGrayscaleWithZeroOpacity() throws IOException {
        var image = new BufferedImage(4096, 16, BufferedImage.TYPE_BYTE_GRAY);
        var raster = image.getRaster();
        int[] stripes = new int[image.getWidth()];
        for (int x = 0; x < stripes.length; x++) {
            stripes[x] = x % 2 == 0 ? 32 : 160;
        }
        for (int y = 0; y < image.getHeight(); y++) {
            raster.setSamples(0, y, image.getWidth(), 1, 0, stripes);
        }

        BufferedImage overlay = render(image, new float[][] {{0}});

        assertThat(overlay.getWidth()).isEqualTo(1024);
        assertThat(overlay.getHeight()).isEqualTo(4);
        assertThat(overlay.getRGB(512, 2)).isEqualTo(0xff606060);
    }

    @Test
    public void downsizesTransparentPortraitAndAlignsOverlayWithMask() throws IOException {
        var image = new BufferedImage(16, 4096, BufferedImage.TYPE_INT_ARGB);
        for (int y = 0; y < image.getHeight(); y++) {
            int argb = y < 2048 ? 0x00336699 : 0x80336699;
            for (int x = 0; x < image.getWidth(); x++) {
                image.setRGB(x, y, argb);
            }
        }
        var png = new ByteArrayOutputStream();
        ImageIO.write(image, "png", png);
        BufferedImage decoded = ImageIO.read(new ByteArrayInputStream(png.toByteArray()));

        BufferedImage overlay = render(decoded, new float[][] {{0}, {1}});

        assertThat(overlay.getWidth()).isEqualTo(4);
        assertThat(overlay.getHeight()).isEqualTo(1024);
        assertThat(overlay.getRGB(2, 0)).isEqualTo(0xff336699);
        assertThat(overlay.getRGB(2, 1023)).isEqualTo(0xffad6a3d);
    }

    private static BufferedImage render(BufferedImage image, float[][] importance) throws IOException {
        byte[] png = Base64.getDecoder().decode(HeatmapModel.renderOverlay(image, importance));
        return ImageIO.read(new ByteArrayInputStream(png));
    }
}
