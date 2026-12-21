plugins {
    java
    checkstyle
    id("org.springframework.boot") version "4.2.1"
    id("com.diffplug.spotless") version "8.12.0"
}

group = "org.busi"
version = "1.0.0"

repositories {
    mavenCentral()
}

java {
    toolchain.languageVersion = JavaLanguageVersion.of(25)
}

dependencies {
    val springBootBom = org.springframework.boot.gradle.plugin.SpringBootPlugin.BOM_COORDINATES
    implementation(platform(springBootBom))
    implementation("org.springframework.boot:spring-boot-starter-webmvc")
    implementation("org.springdoc:springdoc-openapi-starter-webmvc-ui:3.3.0")
    implementation("com.microsoft.onnxruntime:onnxruntime:1.32.0")
    implementation("io.prometheus:prometheus-metrics-core")
    implementation("io.prometheus:prometheus-metrics-exposition-formats")
    implementation("io.prometheus:prometheus-metrics-instrumentation-jvm")
    implementation("io.opentelemetry:opentelemetry-sdk")
    implementation("io.opentelemetry:opentelemetry-exporter-otlp")

    compileOnly("org.projectlombok:lombok")
    annotationProcessor(platform(springBootBom))
    annotationProcessor("org.projectlombok:lombok")

    testImplementation("org.springframework.boot:spring-boot-starter-webmvc-test")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

checkstyle {
    toolVersion = "14.5.0"
    configFile = file("config/checkstyle/checkstyle.xml")
}

spotless {
    java {
        palantirJavaFormat("2.103.0")
    }
}

tasks.bootJar {
    archiveFileName = "busi-api.jar"
}

val repositoryDir = layout.projectDirectory.dir("..").asFile

tasks.bootRun {
    workingDir = repositoryDir
    jvmArgs("--enable-native-access=ALL-UNNAMED", "-Djava.awt.headless=true")
}

tasks.test {
    useJUnitPlatform()
    workingDir = repositoryDir
    jvmArgs("--enable-native-access=ALL-UNNAMED", "-Djava.awt.headless=true")
}
