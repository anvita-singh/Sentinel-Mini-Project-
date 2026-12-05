#include <Wire.h>
#include <Adafruit_AMG88xx.h>
#include <OneWire.h>
#include <DallasTemperature.h>

// ---------------- PIN DEFINITIONS ----------------
const int SDA_PIN      = 21;
const int SCL_PIN      = 22;
const int ONE_WIRE_PIN = 4;   // DS18B20 Data (with 4.7k pull-up to 3V3)
const int ACS_PIN      = 34;  // ACS712 Analog Out (ADC1)
const int HALL_DO_PIN  = 25;  // A3144 Hall Digital Out

// ---------------- SENSOR CONSTANTS ----------------
const uint8_t AMG_ADDR = 0x69;
const uint8_t MPU_ADDR = 0x68;
const float ACS_SENSITIVITY = 0.185; // 0.185 V/A for 5A module (use 0.100 for 20A)

// ---------------- OBJECTS & STATE ----------------
Adafruit_AMG88xx amg;
float thermalPixels[AMG88xx_PIXEL_ARRAY_SIZE];
bool amgReady = false;
bool mpuReady = false;

OneWire oneWire(ONE_WIRE_PIN);
DallasTemperature ds18b20(&oneWire);

float zeroCurrentVoltage = 2.41;

unsigned long hallPulseCount = 0;
int lastHallState = HIGH;
unsigned long lastSampleTime = 0;
const unsigned long SAMPLE_INTERVAL_MS = 1000; // 1 JSON packet per second

void setup() {
  Serial.begin(115200);
  delay(1000);

  // 1. Initialize I2C Bus (AMG8833 + MPU6050)
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setTimeOut(50);

  amgReady = amg.begin(AMG_ADDR);

  // Wake up MPU6050 directly via register 0x6B (works on all original & clone dies)
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);
  Wire.write(0x00);
  if (Wire.endTransmission() == 0) {
    mpuReady = true;
    // Set +/- 8g accelerometer range (4096 LSB/g)
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(0x1C);
    Wire.write(0x10);
    Wire.endTransmission();
    // Set +/- 500 deg/s gyro range (65.5 LSB/deg/s)
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(0x1B);
    Wire.write(0x08);
    Wire.endTransmission();
  }

  // 2. Initialize DS18B20 Temperature Probe
  ds18b20.begin();
  ds18b20.setWaitForConversion(false); // Non-blocking so Hall polling never misses pulses
  ds18b20.requestTemperatures();

  // 3. Initialize Hall RPM Pin
  pinMode(HALL_DO_PIN, INPUT);
  lastHallState = digitalRead(HALL_DO_PIN);

  // 4. Calibrate ACS712 Zero-Current Baseline (keep motor OFF during startup)
  analogReadResolution(12);
  long adcSum = 0;
  for (int i = 0; i < 400; i++) {
    adcSum += analogRead(ACS_PIN);
    delay(2);
  }
  zeroCurrentVoltage = ((adcSum / 400.0) / 4095.0) * 3.3;

  lastSampleTime = millis();
}

void loop() {
  // Continuously poll Hall sensor between 1-second JSON transmissions
  int currentHallState = digitalRead(HALL_DO_PIN);
  if (lastHallState == HIGH && currentHallState == LOW) {
    hallPulseCount++;
  }
  lastHallState = currentHallState;

  unsigned long now = millis();
  if (now - lastSampleTime >= SAMPLE_INTERVAL_MS) {
    float elapsedSec = (now - lastSampleTime) / 1000.0;

    // --- 1. RPM Calculation (1 magnet = 1 pulse/rev) ---
    float rpm = (hallPulseCount * 60.0) / elapsedSec;
    hallPulseCount = 0;

    // --- 2. DS18B20 Probe Temperature ---
    float probeTempC = ds18b20.getTempCByIndex(0);
    if (probeTempC == DEVICE_DISCONNECTED_C || probeTempC < -50.0) {
      probeTempC = 0.0;
    }
    ds18b20.requestTemperatures(); // Trigger next async conversion

    // --- 3. ACS712 Motor Current ---
    long currentAdcSum = 0;
    for (int i = 0; i < 150; i++) {
      currentAdcSum += analogRead(ACS_PIN);
      delayMicroseconds(150);
    }
    float pinVoltage = ((currentAdcSum / 150.0) / 4095.0) * 3.3;
    float currentAmps = abs(pinVoltage - zeroCurrentVoltage) / ACS_SENSITIVITY;
    if (currentAmps < 0.03) currentAmps = 0.0; // Suppress idle noise floor

    // --- 4. MPU6050 Vibration & Gyro ---
    float ax = 0.0, ay = 0.0, az = 0.0, vibMagnitude = 0.0, gyroZ = 0.0;
    if (mpuReady) {
      Wire.beginTransmission(MPU_ADDR);
      Wire.write(0x3B);
      Wire.endTransmission(false);
      Wire.requestFrom(MPU_ADDR, (uint8_t)14, (uint8_t)true);
      if (Wire.available() == 14) {
        int16_t rawAx = (Wire.read() << 8) | Wire.read();
        int16_t rawAy = (Wire.read() << 8) | Wire.read();
        int16_t rawAz = (Wire.read() << 8) | Wire.read();
        Wire.read(); Wire.read(); // Skip internal MPU temp
        int16_t rawGx = (Wire.read() << 8) | Wire.read();
        int16_t rawGy = (Wire.read() << 8) | Wire.read();
        int16_t rawGz = (Wire.read() << 8) | Wire.read();

        ax = (rawAx / 4096.0) * 9.80665;
        ay = (rawAy / 4096.0) * 9.80665;
        az = (rawAz / 4096.0) * 9.80665;
        vibMagnitude = sqrt(ax * ax + ay * ay + az * az);
        gyroZ = rawGz / 65.5;
      }
    }

    // --- 5. AMG8833 8x8 Thermal Grid ---
    float maxThermalC = 0.0;
    float avgThermalC = 0.0;
    if (amgReady) {
      amg.readPixels(thermalPixels);
      float sumTemp = 0.0;
      maxThermalC = thermalPixels[0];
      for (int i = 0; i < 64; i++) {
        sumTemp += thermalPixels[i];
        if (thermalPixels[i] > maxThermalC) maxThermalC = thermalPixels[i];
      }
      avgThermalC = sumTemp / 64.0;
    } else {
      for (int i = 0; i < 64; i++) thermalPixels[i] = 0.0;
    }

    // --- 6. Emit Single-Line JSON Packet for Python Pipeline ---
    Serial.print("{\"timestamp_ms\":");   Serial.print(now);
    Serial.print(",\"probe_temp_c\":");    Serial.print(probeTempC, 2);
    Serial.print(",\"current_a\":");       Serial.print(currentAmps, 3);
    Serial.print(",\"rpm\":");             Serial.print(rpm, 1);
    Serial.print(",\"vibration_ms2\":");   Serial.print(vibMagnitude, 2);
    Serial.print(",\"accel_x\":");         Serial.print(ax, 2);
    Serial.print(",\"accel_y\":");         Serial.print(ay, 2);
    Serial.print(",\"accel_z\":");         Serial.print(az, 2);
    Serial.print(",\"gyro_z\":");          Serial.print(gyroZ, 2);
    Serial.print(",\"thermal_max_c\":");   Serial.print(maxThermalC, 2);
    Serial.print(",\"thermal_avg_c\":");   Serial.print(avgThermalC, 2);
    Serial.print(",\"thermal_grid\":[");
    for (int r = 0; r < 8; r++) {
      Serial.print("[");
      for (int c = 0; c < 8; c++) {
        Serial.print(thermalPixels[r * 8 + c], 1);
        if (c < 7) Serial.print(",");
      }
      Serial.print("]");
      if (r < 7) Serial.print(",");
    }
    Serial.println("]}");

    lastSampleTime = now;
  }
}