package org.busi.api.controller;

import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.BufferUnderflowException;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.zip.CRC32;
import javax.imageio.ImageIO;
import javax.imageio.ImageReader;
import javax.imageio.stream.MemoryCacheImageInputStream;
import org.busi.api.exception.ApiException;
import org.springframework.web.multipart.MultipartFile;

/** Проверяет размер файла, размеры изображения и контрольные суммы PNG перед декодированием. */
public final class PngImages {
    public static final int MAX_FILE_BYTES = 10 * 1024 * 1024;
    public static final int MAX_REQUEST_BYTES = 11 * 1024 * 1024;
    public static final String INVALID_IMAGE = "Не удалось прочитать изображение.";
    public static final String UNSUPPORTED_IMAGE = "Поддерживаются только изображения PNG.";
    public static final String UPLOAD_TOO_LARGE = "Лимиты загрузки: файл 10 МиБ, запрос 11 МиБ, изображение 16 Мп.";
    private static final long MAX_IMAGE_PIXELS = 16_000_000;
    private static final byte[] PNG_SIGNATURE = {(byte) 137, 80, 78, 71, 13, 10, 26, 10};
    private static final int IEND = 0x49454E44;

    private PngImages() {}

    public static BufferedImage decode(MultipartFile upload) {
        if (upload.getSize() > MAX_FILE_BYTES) {
            throw new ApiException(413, UPLOAD_TOO_LARGE);
        }
        try {
            byte[] bytes = upload.getBytes();
            try (var stream = new MemoryCacheImageInputStream(new ByteArrayInputStream(bytes))) {
                var readers = ImageIO.getImageReaders(stream);
                if (!readers.hasNext()) {
                    throw new ApiException(400, INVALID_IMAGE);
                }
                ImageReader reader = readers.next();
                try {
                    if (!"png".equalsIgnoreCase(reader.getFormatName())) {
                        throw new ApiException(415, UNSUPPORTED_IMAGE);
                    }
                    reader.setInput(stream, false, true);
                    if ((long) reader.getWidth(0) * reader.getHeight(0) > MAX_IMAGE_PIXELS) {
                        throw new ApiException(413, UPLOAD_TOO_LARGE);
                    }
                    verifyChunks(bytes);
                    return reader.read(0);
                } finally {
                    reader.dispose();
                }
            }
        } catch (IOException | BufferUnderflowException | IndexOutOfBoundsException error) {
            throw new ApiException(400, INVALID_IMAGE);
        }
    }

    private static void verifyChunks(byte[] bytes) {
        if (!Arrays.equals(PNG_SIGNATURE, Arrays.copyOf(bytes, PNG_SIGNATURE.length))) {
            throw new ApiException(400, INVALID_IMAGE);
        }
        ByteBuffer data = ByteBuffer.wrap(bytes).position(PNG_SIGNATURE.length);
        CRC32 crc = new CRC32();
        while (data.remaining() >= 12) {
            int length = data.getInt();
            int start = data.position();
            int type = data.getInt();
            if (length < 0 || length > data.remaining() - 4) {
                break;
            }
            data.position(data.position() + length);
            int checksum = data.getInt();
            crc.reset();
            crc.update(bytes, start, length + 4);
            if ((int) crc.getValue() != checksum) {
                break;
            }
            if (type == IEND && length == 0) {
                return;
            }
        }
        throw new ApiException(400, INVALID_IMAGE);
    }
}
