package org.busi.api.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.awt.image.BufferedImage;
import java.util.List;
import org.junit.jupiter.api.Test;

/** Проверяет предобработку, softmax и Grad-CAM на фиксированных входных данных. */
public class InferenceMathTest {
    @Test
    public void normalizesRawGrayscaleSamplesInRgbChannelOrder() {
        var image = new BufferedImage(2, 3, BufferedImage.TYPE_BYTE_GRAY);
        image.getRaster().setSamples(0, 0, 2, 3, 0, new int[] {128, 128, 128, 128, 128, 128});
        var config = new ModelBundle.Preprocessing(
                List.of(4, 6),
                "RGB",
                "bilinear",
                new float[] {0.25f, 0.5f, 0.75f},
                new float[] {0.5f, 0.25f, 0.125f},
                ModelBundle.CLASSES);
        float[] tensor = BusiPredictor.preprocess(image, config);
        assertThat(tensor).hasSize(72);
        for (int channel = 0; channel < 3; channel++) {
            float expected = (128 / 255f - config.mean()[channel]) / config.std()[channel];
            for (int i = 0; i < 24; i++) {
                assertThat(tensor[channel * 24 + i]).isEqualTo(expected);
            }
        }
    }

    @Test
    public void preservesBilinearDownsamplingOfNonuniformGrayscale() {
        var image = new BufferedImage(5, 3, BufferedImage.TYPE_BYTE_GRAY);
        image.getRaster()
                .setSamples(0, 0, 5, 3, 0, new int[] {0, 255, 15, 222, 70, 201, 3, 111, 200, 4, 50, 91, 177, 1, 243});
        var config = new ModelBundle.Preprocessing(
                List.of(2, 3),
                "RGB",
                "bilinear",
                new float[] {0.25f, 0.5f, 0.75f},
                new float[] {0.5f, 0.25f, 0.125f},
                ModelBundle.CLASSES);
        int[] resized = {112, 111, 117, 86, 115, 120};
        float[] tensor = BusiPredictor.preprocess(image, config);
        assertThat(tensor).hasSize(3 * resized.length);
        for (int channel = 0; channel < 3; channel++) {
            for (int i = 0; i < resized.length; i++) {
                float expected = (resized[i] / 255f - config.mean()[channel]) / config.std()[channel];
                assertThat(tensor[channel * resized.length + i]).isEqualTo(expected);
            }
        }
    }

    @Test
    public void softmaxIsStableAndRejectsBadModelOutputs() {
        var scores = BusiPredictor.scores(new float[][] {{1000, 1002, 1001}});
        assertThat(scores.label()).isEqualTo("benign");
        assertThat(scores.probabilities().keySet()).containsExactlyElementsOf(ModelBundle.CLASSES);
        assertThat(scores.probabilities().get("benign"))
                .isCloseTo(0.6652409558, org.assertj.core.data.Offset.offset(1e-9));
        assertThatThrownBy(() -> BusiPredictor.scores(new float[][] {{0, Float.NaN, 0}}))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> BusiPredictor.scores(new float[][] {{0, 0}}))
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    public void gradCamWeightsChannelsAndClipsNegativeValues() {
        float[][] importance = HeatmapModel.gradCam(new float[][][] {{{1, 4}}, {{3, 1}}}, new float[] {-2, 2});
        assertThat(importance[0]).containsExactly(2, 0);
    }
}
