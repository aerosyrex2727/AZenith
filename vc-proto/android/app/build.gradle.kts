plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.azenith.vcproto"
    compileSdk = 37
    compileSdkMinor = 2

    defaultConfig {
        applicationId = "com.azenith.vcproto"
        minSdk = 29
        targetSdk = 37
        versionCode = 1
        versionName = "0.1.0-proto"
        ndk {
            abiFilters.add("arm64-v8a")
        }
    }

    signingConfigs {
        create("release") {
            val ksFile = file("azenith.jks")
            val pwd = System.getenv("KS_PWD")
            val alias = System.getenv("KS_ALIAS")
            if (ksFile.exists() && ksFile.length() > 0 &&
                !pwd.isNullOrEmpty() && !alias.isNullOrEmpty()
            ) {
                storeFile = ksFile
                storePassword = pwd
                keyAlias = alias
                keyPassword = pwd
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("release")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
    }

    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
    }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2026.11.01"))
    implementation("androidx.activity:activity-compose:1.13.0")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3:1.5.0")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
}
