#!/usr/bin/env python
"""
  Demo 提取特征，log记录日志，输出保存CSV文件
"""

from __future__ import print_function

import logging
import os

import pandas
import SimpleITK as sitk

import radiomics
from radiomics import featureextractor
from tqdm import tqdm

def main():
  outPath = './pyradiomics\ICH'
  feture_path = "./pyradiomics\ICH"

  inputCSV = os.path.join(outPath, 'TBI.csv')
  outputFilepath = os.path.join(feture_path, 'TBI_pyradiomics.csv')
  progress_filename = os.path.join(outPath, 'pyrad_log.txt')
  params = r'D:\CodeFile\Project\Radiomics\pyradiomics\ICH\ICH-CT.yaml'

  # Configure logging
  # 配置log，常用logging.getlogger()初始化对象
  rLogger = logging.getLogger('radiomics')

  # Set logging level
  # rLogger.setLevel(logging.INFO)  # Not needed, default log level of logger is INFO

  # Create handler for writing to log file
  # handler = logging.FileHandler(filename=progress_filename, mode='w')
  # handler.setFormatter(logging.Formatter('%(levelname)s:%(name)s: %(message)s'))
  # rLogger.addHandler(handler)

  # 初始化batch的log
  logger = rLogger.getChild('batch')

  # Set verbosity level for output to stderr (default level = WARNING)
  # radiomics.setVerbosity(logging.INFO)

  logger.info('pyradiomics version: %s', radiomics.__version__)  # info()用于纪律debug级别消息
  logger.info('Loadeing CSV')

  """如上code，等同batchproseccing.py"""

  # pandas读取输入数据的文件名列表，并旋转
  try:
    flists = pandas.read_csv(inputCSV).T
  except Exception:
    logger.error('CSV READ FAILED', exc_info=True)
    exit(-1)

  logger.info('Loading Done')
  logger.info('Patients: %d', len(flists.columns))  # 返回列名

  # 初始化extractor
  if os.path.isfile(params):
    extractor = featureextractor.RadiomicsFeatureExtractor(params)
  else:
    settings = {}
    settings['binWidth'] = 25
    settings['resampledPixelSpacing'] = None  # [3,3,3]
    settings['interpolator'] = sitk.sitkBSpline
    settings['enableCExtensions'] = True

    extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
    # extractor.enableInputImages(wavelet= {'level': 2})

  logger.info('Enabled input images types: %s', extractor.enabledImagetypes)
  logger.info('Enabled features: %s', extractor.enabledFeatures)
  logger.info('Current settings: %s', extractor.settings)

  # 保存结果
  results = pandas.DataFrame()

  # 按照文件循环，提取特征
  for entry in flists:  # Loop over all columns，entry是列的index，为数字
    logger.info("(%d/%d) Processing Patient (Image: %s, Mask: %s)",
                entry + 1,
                len(flists),
                flists[entry]['image_path'],
                flists[entry]['mask_path'])  # log.info真多真烦，nmsl

    imageFilepath = flists[entry]['image_path']
    maskFilepath = flists[entry]['mask_path']
    label = flists[entry].get('Label', None)  # label应该是诊断结果，如果没有label，则返回None，本项目无label

    if str(label).isdigit():  # isdigit():判断是否只由数字组成
      label = int(label)
    else:
      label = None

    if (imageFilepath is not None) and (maskFilepath is not None):
      featureVector = flists[entry]  # 还是读取列表
      featureVector['image_path'] = os.path.basename(imageFilepath)  # 只保留文件名，不要路径名，用于结果保存，本身无意义，只是读个文件名保存下来
      featureVector['mask_path'] = os.path.basename(maskFilepath)

      # 提取特征，并保存为pandas的dataframe格式
      try:
        # PyRadiomics returns the result as an ordered dictionary, which can be easily converted to a pandas 5Series
        # The keys in the dictionary will be used as the index (labels for the rows), with the values of the features
        # as the values in the rows.
        result = pandas.Series(extractor.execute(imageFilepath, maskFilepath, label))
        featureVector = featureVector._append(result)
      except Exception:
        logger.error('FEATURE EXTRACTION FAILED:', exc_info=True)

      # To add the calculated features for this case to our data frame, the series must have a name (which will be the
      # name of the column.
      featureVector.name = entry
      # By specifying an 'outer' join, all calculated features are added to the data frame, including those not
      # calculated for previous cases. This also ensures we don't end up with an empty frame, as for the first patient
      # it is 'joined' with the empty data frame.
      results = results.join(featureVector, how='outer')  # 将本slice提取的特征结果加入为result的一行， If feature extraction failed, results will be all NaN

  logger.info('Extraction complete, writing CSV')
  # .T transposes the data frame, so that each line will represent one patient, with the extracted features as columns
  results.T.to_csv(outputFilepath, index=False, na_rep='NaN')  # 旋转回来，并保存为CSV文件
  logger.info('CSV writing complete')


if __name__ == '__main__':
  main()
