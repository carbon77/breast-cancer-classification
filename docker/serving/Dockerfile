FROM eclipse-temurin:25-jdk-noble AS build
WORKDIR /workspace
COPY --chmod=0755 serving/gradlew ./
COPY serving/gradle/ gradle/
COPY serving/settings.gradle.kts serving/build.gradle.kts ./
COPY serving/src/main/ src/main/
RUN --mount=type=cache,target=/root/.gradle ./gradlew --no-daemon bootJar

FROM eclipse-temurin:25-jre-noble
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --no-create-home busi
WORKDIR /app
COPY --from=build /workspace/build/libs/busi-api.jar ./busi-api.jar
USER 10001
EXPOSE 8000
ENTRYPOINT ["java", "--enable-native-access=ALL-UNNAMED", "-Djava.awt.headless=true", "-jar", "busi-api.jar"]
